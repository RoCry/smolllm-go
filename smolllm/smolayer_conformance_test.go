package smolllm

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// smolayerDir holds Chat Completions SSE recorded from smolayer plus the
// expected results derived from those bytes with jq (see its README). The same
// directory, byte for byte, is replayed by the Python port.
const smolayerDir = "testdata/smolayer"

type smolayerExpectedCall struct {
	ID        string `json:"id"`
	Name      string `json:"name"`
	Arguments string `json:"arguments"`
}

type smolayerExpected struct {
	Content        string                 `json:"content"`
	Reasoning      string                 `json:"reasoning"`
	ToolCalls      []smolayerExpectedCall `json:"tool_calls"`
	ReasoningItems []string               `json:"reasoning_items"`
	FinishReason   string                 `json:"finish_reason"`
	Usage          struct {
		PromptTokens     int `json:"prompt_tokens"`
		CompletionTokens int `json:"completion_tokens"`
		CachedTokens     int `json:"cached_tokens"`
		ReasoningTokens  int `json:"reasoning_tokens"`
	} `json:"usage"`
}

func TestSmolayerFixturesConform(t *testing.T) {
	t.Parallel()
	sseFiles, err := filepath.Glob(filepath.Join(smolayerDir, "*.sse"))
	require.NoError(t, err)
	require.NotEmpty(t, sseFiles, "no smolayer fixtures found")

	for _, sseFile := range sseFiles {
		name := strings.TrimSuffix(filepath.Base(sseFile), ".sse")
		t.Run(name, func(t *testing.T) {
			t.Parallel()
			sse, err := os.ReadFile(sseFile)
			require.NoError(t, err)
			rawExpected, err := os.ReadFile(filepath.Join(smolayerDir, name+".expected.json"))
			require.NoError(t, err)
			var want smolayerExpected
			require.NoError(t, json.Unmarshal(rawExpected, &want))

			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
				w.Header().Set("Content-Type", "text/event-stream")
				writeFakeResponse(t, w, string(sse))
			}))
			defer srv.Close()

			msg := requireAnswered(t, drain(Stream(context.Background(),
				RequestFromMessages([]Message{User("hi")}),
				WithModel(testChatModel), withTestProvider(srv.URL+"/", "k"))))

			assert.Equal(t, want.Content, msg.Content)
			assert.Equal(t, want.Reasoning, msg.Reasoning)
			assert.Equal(t, want.FinishReason, msg.FinishReason)
			assert.Equal(t, want.ReasoningItems, reasoningItemsOrEmpty(msg))
			require.Len(t, msg.ToolCalls, len(want.ToolCalls))
			for i, call := range want.ToolCalls {
				assert.Equal(t, call.ID, msg.ToolCalls[i].ID)
				assert.Equal(t, call.Name, msg.ToolCalls[i].Function.Name)
				assert.Equal(t, call.Arguments, msg.ToolCalls[i].Function.Arguments)
			}
			assert.False(t, msg.Usage.Estimated, "smolayer reports usage")
			assert.Equal(t, want.Usage.PromptTokens, msg.Usage.Input+msg.Usage.CacheRead)
			assert.Equal(t, want.Usage.CompletionTokens, msg.Usage.Output)
			assert.Equal(t, want.Usage.CachedTokens, msg.Usage.CacheRead)
			assert.Equal(t, want.Usage.ReasoningTokens, msg.Usage.Reasoning)
		})
	}
}

// reasoningItemsOrEmpty maps the omitted-when-empty field onto the fixtures'
// explicit empty list.
func reasoningItemsOrEmpty(msg *AssistantMessage) []string {
	if msg.ReasoningItems == nil {
		return []string{}
	}
	return msg.ReasoningItems
}
