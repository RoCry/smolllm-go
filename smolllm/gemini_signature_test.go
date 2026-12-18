package smolllm

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

const geminiOpenAIBase = "https://generativelanguage.googleapis.com/v1beta/openai/"

// replayedCall is a tool call as another leg or a client returns it.
func replayedCall(id string, extra map[string]json.RawMessage) ToolCall {
	return ToolCall{
		ID: id, Type: toolTypeFunction,
		Function: ToolCallFunction{Name: testToolName, Arguments: weatherArgs}, Extra: extra,
	}
}

func toolLoop(calls ...ToolCall) Request {
	results := make([]Message, 0, len(calls))
	for _, call := range calls {
		results = append(results, ToolResult(call.ID, `{"temp_c":18}`))
	}
	return RequestFromMessages(append([]Message{
		User("weather in Paris?"),
		AssistantToolCalls("", calls),
	}, results...))
}

// sentToolCalls returns the tool_calls of the replayed assistant turn exactly as
// the request body carries them.
func sentToolCalls(t *testing.T, body []byte) []map[string]any {
	t.Helper()
	var payload struct {
		Messages []struct {
			ToolCalls []map[string]any `json:"tool_calls"`
		} `json:"messages"`
	}
	require.NoError(t, json.Unmarshal(body, &payload))
	require.GreaterOrEqual(t, len(payload.Messages), 2)
	return payload.Messages[1].ToolCalls
}

func signatureOf(t *testing.T, call map[string]any) any {
	t.Helper()
	extra, ok := call[extraContentKey].(map[string]any)
	if !ok {
		return nil
	}
	google, ok := extra["google"].(map[string]any)
	if !ok {
		return nil
	}
	return google["thought_signature"]
}

func object(t *testing.T, value any) map[string]any {
	t.Helper()
	fields, ok := value.(map[string]any)
	require.True(t, ok, "want a JSON object, got %T", value)
	return fields
}

func buildFor(t *testing.T, providerName, baseURL string, req Request) []byte {
	t.Helper()
	_, body, _, err := buildRequestPayload(req, "gemini-4-hydrogen", providerName, baseURL, nil, chatOptions(true))
	require.NoError(t, err)
	return body
}

// A call another leg issued reaches a Gemini leg under a project-named
// provider (gemini-zelna): Gemini 400s without a signature, so every call in
// the unsigned turn gets the dummy.
func TestGeminiFillsDummySignatureOnUnsignedCalls(t *testing.T) {
	t.Parallel()
	body := buildFor(t, "gemini-zelna", geminiOpenAIBase,
		toolLoop(replayedCall("call_a", nil), replayedCall("call_b", nil)))

	calls := sentToolCalls(t, body)
	require.Len(t, calls, 2)
	for _, call := range calls {
		assert.Equal(t, geminiSkipSignature, signatureOf(t, call))
		assert.Equal(t, testToolName, object(t, call["function"])["name"])
	}
}

func TestGeminiNeverOverwritesARealSignature(t *testing.T) {
	t.Parallel()
	signed := replayedCall("call_a", map[string]json.RawMessage{
		extraContentKey: json.RawMessage(`{"google":{"thought_signature":"real-sig"}}`),
	})
	// Gemini signs only the first call of a parallel batch; the turn is replayed
	// as issued.
	body := buildFor(t, providerGemini, geminiOpenAIBase, toolLoop(signed, replayedCall("call_b", nil)))

	calls := sentToolCalls(t, body)
	require.Len(t, calls, 2)
	assert.Equal(t, "real-sig", signatureOf(t, calls[0]))
	assert.NotContains(t, calls[1], extraContentKey)
}

func TestGeminiFillKeepsOtherExtraContent(t *testing.T) {
	t.Parallel()
	call := replayedCall("call_a", map[string]json.RawMessage{
		extraContentKey: json.RawMessage(`{"google":{"other":1},"vendor":{"x":true}}`),
	})
	body := buildFor(t, providerGemini, "https://proxy.example/v1", toolLoop(call))

	calls := sentToolCalls(t, body)
	require.Len(t, calls, 1)
	extra := object(t, calls[0][extraContentKey])
	assert.Equal(t, map[string]any{"x": true}, extra["vendor"])
	google := object(t, extra["google"])
	assert.InDelta(t, 1, google["other"], 1e-9)
	assert.Equal(t, geminiSkipSignature, google["thought_signature"])
}

// smolayer ignores unknown fields but OpenAI may reject them: the dummy goes
// only to Gemini.
func TestNonGeminiProvidersGetNoDummySignature(t *testing.T) {
	t.Parallel()
	for _, tc := range []struct{ provider, base string }{
		{providerOpenAI, providers[providerOpenAI].BaseURL},
		{"smolayer", "http://127.0.0.1:8317/v1"},
	} {
		body := buildFor(t, tc.provider, tc.base, toolLoop(replayedCall("call_a", nil)))
		calls := sentToolCalls(t, body)
		require.Len(t, calls, 1, tc.provider)
		assert.NotContains(t, calls[0], extraContentKey, tc.provider)
	}
}

func TestGeminiFillRejectsMalformedExtraContent(t *testing.T) {
	t.Parallel()
	call := replayedCall("call_a", map[string]json.RawMessage{extraContentKey: json.RawMessage(`"oops"`)})
	_, _, _, err := buildRequestPayload(toolLoop(call), "m", providerGemini, geminiOpenAIBase, nil, chatOptions(true))
	require.ErrorContains(t, err, "extra_content is not an object")
}

// The filled signature reaches the wire through Ask, and a plain turn with no
// tool calls passes untouched.
func TestGeminiDummySignatureReachesTheWire(t *testing.T) {
	t.Parallel()
	var body []byte
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var raw json.RawMessage
		if err := json.NewDecoder(r.Body).Decode(&raw); err != nil {
			t.Errorf("decode request: %v", err)
			return
		}
		body = raw
		writeChatSuccess(t, w, "It is 18C in Paris.", "stop")
	}))
	defer srv.Close()

	msg := Ask(context.Background(), toolLoop(replayedCall(testCallID, nil)),
		WithModel("gemini/gemini-4-hydrogen"), WithProvider(providerGemini, testProviderConfig(srv.URL, "k")))
	requireAnswered(t, msg)

	calls := sentToolCalls(t, body)
	require.Len(t, calls, 1)
	assert.Equal(t, geminiSkipSignature, signatureOf(t, calls[0]))
	assert.Equal(t, testCallID, calls[0]["id"])
}
