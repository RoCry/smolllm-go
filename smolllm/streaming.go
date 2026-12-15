package smolllm

import (
	"bufio"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"log/slog"
	"strings"
	"time"
)

// delta is a single streamed fragment: answer text, thinking text, or both.
type delta struct {
	Content   string
	Reasoning string
}

// IsEmpty reports whether the fragment carries neither content nor reasoning.
func (d delta) IsEmpty() bool { return d.Content == "" && d.Reasoning == "" }

type streamDelta struct {
	Content          *string         `json:"content"`
	Refusal          string          `json:"refusal"`
	ReasoningContent *string         `json:"reasoning_content"` // DeepSeek, vLLM, LiteLLM
	Reasoning        *string         `json:"reasoning"`         // Ollama
	ToolCalls        []toolCallDelta `json:"tool_calls"`
	// ReasoningItems are opaque tokens a gateway (smolayer) mints for the
	// provider's reasoning, to be echoed back verbatim on the next turn.
	ReasoningItems []string `json:"reasoning_items"`
}

type streamChoice struct {
	Delta        *streamDelta `json:"delta"`
	FinishReason *string      `json:"finish_reason"`
}

type streamChunk struct {
	Choices []streamChoice `json:"choices"`
	Usage   *usageChunk    `json:"usage"`
	// Error is a failure reported in band. Gateways (smolayer, smolllm-server)
	// send it once the status line is long gone, so it is the only signal that
	// the turn did not finish.
	Error json.RawMessage `json:"error"`
}

// legOutcome is what one leg's stream produced.
type legOutcome struct {
	usage        reportedUsage
	finishReason string
	toolCalls    []ToolCall
	// toolIndexes are the provider slot numbers of toolCalls, in the same order,
	// so terminal tool-call events match the streamed fragments.
	toolIndexes []int
	ttft        time.Duration
	err         error
}

// streamSink receives what the parser pulls off the wire. The chain implements
// it to turn fragments into events and accumulate the assistant turn.
type streamSink interface {
	// text records answer or thinking text.
	text(fragment delta)
	// toolFragment records one streamed tool-call fragment.
	toolFragment(fragment toolCallFragment)
	// reasoningItems records opaque reasoning tokens, verbatim.
	reasoningItems(items []string)
	// toolAccumulator is where assembled tool calls are built. The sink owns it
	// so the accumulated turn and the streamed events cannot drift apart.
	toolAccumulator() *toolCallAccumulator
}

// consumeLegStream reads one leg's SSE body to completion, pushing everything it
// finds into sink. It runs on the chain's own goroutine, so it blocks rather
// than forwarding through a channel.
func consumeLegStream(
	ctx context.Context,
	logger *slog.Logger,
	body io.Reader,
	start time.Time,
	sink streamSink,
) legOutcome {
	scanner := bufio.NewScanner(body)
	scanner.Buffer(make([]byte, 0, 64*1024), 2*1024*1024)

	var (
		firstToken   time.Time
		filter       thinkTagFilter
		usage        reportedUsage
		finishReason string
		err          error
	)
	tools := sink.toolAccumulator()

Loop:
	for scanner.Scan() {
		select {
		case <-ctx.Done():
			err = ctx.Err()
			break Loop
		default:
		}

		var fragment delta
		fragment, err = parseChunkLine(logger, scanner.Text(), &usage, &finishReason, tools, sink)
		if err != nil {
			break
		}

		fragment = filter.Feed(fragment)
		// A tool-call fragment is a token too: a tool-only turn has a real TTFT.
		if firstToken.IsZero() && (!fragment.IsEmpty() || len(tools.slots) > 0) {
			firstToken = time.Now().UTC()
		}
		if fragment.IsEmpty() {
			continue
		}
		sink.text(fragment)
	}

	// Flush any text held back while a partial <think> tag was buffered.
	if final := filter.Flush(); !final.IsEmpty() {
		sink.text(final)
	}

	if err == nil {
		err = scanner.Err()
	}
	if err == nil && ctx.Err() != nil {
		err = ctx.Err()
	}

	return legOutcome{
		usage:        usage,
		finishReason: finishReason,
		toolCalls:    tools.result(),
		toolIndexes:  tools.sortedIndexes(),
		ttft:         computeTTFT(firstToken, start),
		err:          err,
	}
}

// parseChunkLine decodes one SSE line. usage, finishReason, tools and sink may
// each be nil when a caller only wants the text fragment.
func parseChunkLine(
	logger *slog.Logger,
	line string,
	usage *reportedUsage,
	finishReason *string,
	tools *toolCallAccumulator,
	sink streamSink,
) (delta, error) {
	empty := delta{Content: "", Reasoning: ""}

	trimmed := strings.TrimSpace(line)
	if trimmed == "" || trimmed == "data: [DONE]" || !strings.HasPrefix(trimmed, "data:") {
		return empty, nil
	}
	payload := strings.TrimSpace(trimmed[len("data:"):])
	if payload == "" {
		return empty, nil
	}

	var chunk streamChunk
	if err := json.Unmarshal([]byte(payload), &chunk); err != nil {
		logger.Error("malformed streaming chunk", "error", err)
		return empty, fmt.Errorf("malformed streaming chunk: %w", err)
	}

	if !isJSONNull(chunk.Error) {
		return empty, fmt.Errorf("provider reported a stream error: %s", streamErrorMessage(chunk.Error))
	}

	if usage != nil && chunk.Usage != nil {
		usage.usage = parseUsage(*chunk.Usage)
		usage.reported = true
	}
	if finishReason != nil && len(chunk.Choices) > 0 && chunk.Choices[0].FinishReason != nil {
		*finishReason = *chunk.Choices[0].FinishReason
	}

	if len(chunk.Choices) == 0 || chunk.Choices[0].Delta == nil {
		logger.Debug("stream chunk missing delta")
		return empty, nil
	}

	streamed := chunk.Choices[0].Delta
	if tools != nil && len(streamed.ToolCalls) > 0 {
		var observe func(toolCallFragment)
		if sink != nil {
			observe = sink.toolFragment
		}
		tools.feed(streamed.ToolCalls, observe)
	}
	if sink != nil && len(streamed.ReasoningItems) > 0 {
		sink.reasoningItems(streamed.ReasoningItems)
	}

	// A refusal is visible answer text. Prefer content when a gateway fills
	// both fields, so a mirrored refusal never appears twice.
	content := streamed.Refusal
	if streamed.Content != nil && *streamed.Content != "" {
		content = *streamed.Content
	}
	reasoning := extractReasoning(streamed)
	if content == "" && reasoning == "" {
		return empty, nil
	}
	return delta{Content: content, Reasoning: reasoning}, nil
}

func isJSONNull(raw json.RawMessage) bool {
	trimmed := strings.TrimSpace(string(raw))
	return trimmed == "" || trimmed == "null"
}

// streamErrorMessage reads the message out of an in-band error, which arrives
// either as an OpenAI error object or a bare string. Anything else is quoted raw
// so the failure never loses its only explanation.
func streamErrorMessage(raw json.RawMessage) string {
	var object struct {
		Message string `json:"message"`
	}
	if err := json.Unmarshal(raw, &object); err == nil && object.Message != "" {
		return object.Message
	}
	var text string
	if err := json.Unmarshal(raw, &text); err == nil && text != "" {
		return text
	}
	return string(raw)
}

func extractReasoning(d *streamDelta) string {
	if d.ReasoningContent != nil && *d.ReasoningContent != "" {
		return *d.ReasoningContent
	}
	if d.Reasoning != nil && *d.Reasoning != "" {
		return *d.Reasoning
	}
	return ""
}

func computeTTFT(firstToken time.Time, start time.Time) time.Duration {
	if firstToken.IsZero() {
		return -1
	}
	ttft := firstToken.Sub(start)
	if ttft < 0 {
		return 0
	}
	return ttft
}
