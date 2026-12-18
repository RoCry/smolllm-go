package smolllm

import (
	"encoding/json"
	"fmt"
	neturl "net/url"
	"strings"
)

const (
	// geminiAPIHost serves Gemini's OpenAI-compatible endpoint. A provider
	// configured under another name (gemini-<project>) is still Gemini when its
	// base URL points here.
	geminiAPIHost = "generativelanguage.googleapis.com"
	// geminiSkipSignature is Gemini's documented dummy thought signature: it
	// tells the validator to accept a function call it did not sign.
	geminiSkipSignature = "skip_thought_signature_validator"
	// extraContentKey is the tool-call field Gemini nests its signature under.
	extraContentKey = "extra_content"
)

// isGeminiEndpoint reports whether a request goes to Gemini's API, by provider
// name or by the host it is sent to.
func isGeminiEndpoint(providerName, requestURL string) bool {
	if providerName == providerGemini {
		return true
	}
	parsed, err := neturl.Parse(requestURL)
	return err == nil && strings.EqualFold(parsed.Hostname(), geminiAPIHost)
}

// fillGeminiThoughtSignatures gives every replayed assistant tool-call turn
// that carries no thought signature Gemini's dummy one.
//
// Gemini answers 400 "Function call is missing a thought_signature" when a
// replayed call lacks extra_content.google.thought_signature. Calls another leg
// of the chain issued (smolayer, any non-Gemini provider) or a client that never
// kept signatures arrive without one. A turn where any call carries a real
// signature is left exactly as Gemini issued it: in a parallel batch only the
// first call is signed.
func fillGeminiThoughtSignatures(body []byte) ([]byte, error) {
	var payload map[string]json.RawMessage
	if err := json.Unmarshal(body, &payload); err != nil {
		return nil, fmt.Errorf("decode request body for thought signatures: %w", err)
	}
	var messages []map[string]json.RawMessage
	if err := json.Unmarshal(payload["messages"], &messages); err != nil {
		return nil, fmt.Errorf("decode messages for thought signatures: %w", err)
	}

	changed := false
	for idx, msg := range messages {
		raw, ok := msg["tool_calls"]
		if !ok || isJSONNull(raw) {
			continue
		}
		var calls []map[string]json.RawMessage
		if err := json.Unmarshal(raw, &calls); err != nil {
			return nil, fmt.Errorf("decode message #%d tool_calls: %w", idx, err)
		}
		signed, err := anyCallSigned(calls)
		if err != nil {
			return nil, fmt.Errorf("message #%d: %w", idx, err)
		}
		if signed || len(calls) == 0 {
			continue
		}
		for i := range calls {
			if signErr := signWithDummy(calls[i]); signErr != nil {
				return nil, fmt.Errorf("message #%d tool call #%d: %w", idx, i, signErr)
			}
		}
		encoded, err := json.Marshal(calls)
		if err != nil {
			return nil, fmt.Errorf("encode message #%d tool_calls: %w", idx, err)
		}
		msg["tool_calls"] = encoded
		changed = true
	}
	if !changed {
		return body, nil
	}

	encoded, err := json.Marshal(messages)
	if err != nil {
		return nil, fmt.Errorf("encode messages with thought signatures: %w", err)
	}
	payload["messages"] = encoded
	out, err := json.Marshal(payload)
	if err != nil {
		return nil, fmt.Errorf("encode request body with thought signatures: %w", err)
	}
	return out, nil
}

// googleExtra decodes a call's extra_content and its google object. Either may
// be absent; one that is present but not an object is an error.
func googleExtra(call map[string]json.RawMessage) (map[string]json.RawMessage, map[string]json.RawMessage, error) {
	var extra, google map[string]json.RawMessage
	if raw, ok := call[extraContentKey]; ok && !isJSONNull(raw) {
		if err := json.Unmarshal(raw, &extra); err != nil {
			return nil, nil, fmt.Errorf("extra_content is not an object: %w", err)
		}
	}
	if raw, ok := extra["google"]; ok && !isJSONNull(raw) {
		if err := json.Unmarshal(raw, &google); err != nil {
			return nil, nil, fmt.Errorf("extra_content.google is not an object: %w", err)
		}
	}
	return extra, google, nil
}

func anyCallSigned(calls []map[string]json.RawMessage) (bool, error) {
	for i, call := range calls {
		_, google, err := googleExtra(call)
		if err != nil {
			return false, fmt.Errorf("tool call #%d: %w", i, err)
		}
		var signature string
		if raw, ok := google["thought_signature"]; ok && json.Unmarshal(raw, &signature) == nil && signature != "" {
			return true, nil
		}
	}
	return false, nil
}

// signWithDummy sets the dummy signature, keeping any other extra_content and
// google keys the call carries.
func signWithDummy(call map[string]json.RawMessage) error {
	extra, google, err := googleExtra(call)
	if err != nil {
		return err
	}
	if extra == nil {
		extra = make(map[string]json.RawMessage, 1)
	}
	if google == nil {
		google = make(map[string]json.RawMessage, 1)
	}
	signature, err := json.Marshal(geminiSkipSignature)
	if err != nil {
		return fmt.Errorf("encode dummy signature: %w", err)
	}
	google["thought_signature"] = signature
	if extra["google"], err = json.Marshal(google); err != nil {
		return fmt.Errorf("encode extra_content.google: %w", err)
	}
	if call[extraContentKey], err = json.Marshal(extra); err != nil {
		return fmt.Errorf("encode extra_content: %w", err)
	}
	return nil
}
