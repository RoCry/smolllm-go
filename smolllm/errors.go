package smolllm

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"strings"
)

// ErrEmptyResponse identifies a completed turn without text, reasoning or tool calls.
var ErrEmptyResponse = errors.New("empty response")

// HTTPError represents a non-2xx response from an LLM provider.
type HTTPError struct {
	StatusCode int
	Body       string
	// NoRetry records `x-should-retry: false`: the responder (a gateway such as
	// smolayer) already retried its own upstream, so another attempt at this leg
	// only stacks retries and the chain should move on.
	NoRetry bool
}

func (e *HTTPError) Error() string {
	return fmt.Sprintf("http error %d: %s", e.StatusCode, e.Body)
}

// headerShouldRetry is the OpenAI SDKs' retry override header.
const headerShouldRetry = "X-Should-Retry"

func httpError(resp *http.Response) error {
	noRetry := strings.EqualFold(strings.TrimSpace(resp.Header.Get(headerShouldRetry)), "false")
	body, readErr := io.ReadAll(resp.Body)
	if readErr != nil {
		return &HTTPError{StatusCode: resp.StatusCode, Body: fmt.Sprintf("read body: %v", readErr), NoRetry: noRetry}
	}
	message := strings.TrimSpace(string(body))
	if message == "" {
		message = http.StatusText(resp.StatusCode)
	}
	return &HTTPError{StatusCode: resp.StatusCode, Body: message, NoRetry: noRetry}
}

// Disposition says what the fallback chain does about a leg failure.
type Disposition int

const (
	// DispositionRetry re-attempts the same leg after a backoff wait.
	DispositionRetry Disposition = iota
	// DispositionAdvance moves to the next leg of the chain.
	DispositionAdvance
	// DispositionAbort stops the chain immediately without advancing.
	DispositionAbort
)

// String names the disposition for logs and error text.
func (d Disposition) String() string {
	switch d {
	case DispositionRetry:
		return "retry"
	case DispositionAdvance:
		return "advance"
	case DispositionAbort:
		return "abort"
	default:
		return "unknown"
	}
}

// LegError is one leg's failure, carrying the routing identity that failed and
// the policy decision the chain took because of it.
type LegError struct {
	Provider    string
	Model       string
	ModelName   string
	APIKeyHint  string
	Retry       int
	StatusCode  int // 0 when the failure was not an HTTP response
	Disposition Disposition
	Err         error
}

func (e *LegError) Error() string {
	model := e.Model
	if model == "" {
		model = "<unresolved>"
	}
	if e.Retry > 0 {
		return fmt.Sprintf("leg %q (retry %d): %v", model, e.Retry, e.Err)
	}
	return fmt.Sprintf("leg %q: %v", model, e.Err)
}

func (e *LegError) Unwrap() error { return e.Err }

// MarshalJSON renders the classification plus the cause's message. The cause is
// an arbitrary error, which would otherwise serialize to an empty object and
// lose the only part a reader needs.
func (e *LegError) MarshalJSON() ([]byte, error) {
	wire := legErrorWire{
		Provider:    e.Provider,
		Model:       e.Model,
		ModelName:   e.ModelName,
		APIKeyHint:  e.APIKeyHint,
		Retry:       e.Retry,
		StatusCode:  e.StatusCode,
		Disposition: e.Disposition.String(),
		Message:     "",
	}
	if e.Err != nil {
		wire.Message = e.Err.Error()
	}
	encoded, err := json.Marshal(wire)
	if err != nil {
		return nil, fmt.Errorf("encode leg error: %w", err)
	}
	return encoded, nil
}

type legErrorWire struct {
	Provider    string `json:"provider,omitempty"`
	Model       string `json:"model"`
	ModelName   string `json:"model_name,omitempty"`
	APIKeyHint  string `json:"api_key_hint,omitempty"`
	Retry       int    `json:"retry"`
	StatusCode  int    `json:"status_code,omitempty"`
	Disposition string `json:"disposition"`
	Message     string `json:"message"`
}

// newLegError classifies a leg failure and records what failed. call is nil when
// the leg could not even be prepared, which is itself a leg-local problem.
func newLegError(call *preparedCall, model string, retry int, err error) *LegError {
	leg := &LegError{
		Provider:    "",
		Model:       strings.TrimSpace(model),
		ModelName:   "",
		APIKeyHint:  "",
		Retry:       retry,
		StatusCode:  0,
		Disposition: Classify(err),
		Err:         err,
	}
	if call != nil {
		leg.Provider = call.Provider.Name
		leg.Model = call.Model
		leg.ModelName = call.ModelName
		leg.APIKeyHint = previewAPIKey(call.APIKey)
	}
	var httpErr *HTTPError
	if errors.As(err, &httpErr) {
		leg.StatusCode = httpErr.StatusCode
	}
	return leg
}

// Classify maps a leg failure to the disposition the chain applies. It is
// exported so a caller can reuse the same policy; the chain applies it already.
//
// The split turns on whether the failure says anything about the *next* leg. A
// malformed request is chain-global and aborts; a credential or quota problem
// belongs to one leg's provider, so the chain advances past it.
func Classify(err error) Disposition {
	if err == nil {
		return DispositionAdvance
	}

	// A cancelled or expired call is the caller's decision, not the provider's.
	if errors.Is(err, context.Canceled) || errors.Is(err, context.DeadlineExceeded) {
		return DispositionAbort
	}

	var httpErr *HTTPError
	if errors.As(err, &httpErr) {
		switch httpErr.StatusCode {
		case http.StatusBadRequest, http.StatusUnprocessableEntity:
			// Usually the request shape is wrong for every provider, so retrying
			// it anywhere else only burns quota. A body that blames something
			// only this leg owns says otherwise.
			if legLocalRejection(httpErr.Body) {
				return DispositionAdvance
			}
			return DispositionAbort
		case http.StatusInternalServerError, http.StatusBadGateway,
			http.StatusServiceUnavailable, http.StatusGatewayTimeout, statusOverloaded:
			if httpErr.NoRetry {
				return DispositionAdvance
			}
			return DispositionRetry
		default:
			// 401, 403, 404, 413 and 429 are leg-local: another provider with
			// different credentials, catalogue or capacity may succeed. A 413
			// can describe a provider's request-size or per-request TPM limit.
			return DispositionAdvance
		}
	}

	// Connection, DNS, TLS and EOF failures, an exhausted leg budget, plus the
	// post-response guards, all describe this leg only.
	return DispositionAdvance
}

// legLocalParams are the OpenAI-style `error.param` values that blame the leg,
// not the request: `model` is this provider's catalogue or login (smolayer names
// it for an unknown or logged-out provider), `response_format` a format this
// provider cannot honour (smolayer's WorkBuddy and Qoder refuse json_object),
// `reasoning_effort` a setting this model does not take as asked (OpenAI refuses
// it beside function tools on some models).
var legLocalParams = map[string]bool{"model": true, "response_format": true, "reasoning_effort": true}

// legLocalCodes are the OpenAI `error.code` values that blame the leg: a
// parameter or value this model does not take, a model this provider does not
// serve, a key this provider does not accept.
var legLocalCodes = map[string]bool{
	"unsupported_parameter": true,
	"unsupported_value":     true,
	"model_not_found":       true,
	"invalid_api_key":       true,
}

// creditBalanceTooLow is how Anthropic words an exhausted API balance: a 400 with
// type invalid_request_error and neither `param` nor `code`, so only the message
// tells it from a malformed request.
const creditBalanceTooLow = "credit balance is too low"

// legLocalRejection reports whether a 400/422 body is an OpenAI-shaped error
// whose `param` or `code` names something another leg may not share, or whose
// message says this leg's account is out of credit. Any other body, including
// one that is not JSON, keeps the caller-fault reading.
func legLocalRejection(body string) bool {
	var wire struct {
		Error struct {
			Message any `json:"message"`
			Param   any `json:"param"`
			Code    any `json:"code"`
		} `json:"error"`
	}
	if json.Unmarshal([]byte(body), &wire) != nil {
		return false
	}
	// Any field may be null or, from some providers, a number.
	if message, ok := wire.Error.Message.(string); ok &&
		strings.Contains(strings.ToLower(message), creditBalanceTooLow) {
		return true
	}
	if param, ok := wire.Error.Param.(string); ok && legLocalParams[param] {
		return true
	}
	code, ok := wire.Error.Code.(string)
	return ok && legLocalCodes[code]
}

// statusOverloaded is Anthropic's non-standard "overloaded" status.
const statusOverloaded = 529

// asLegError returns err as a LegError, wrapping it when a leg failed before it
// could resolve its own routing identity.
func asLegError(model string, err error) *LegError {
	var leg *LegError
	if errors.As(err, &leg) {
		return leg
	}
	return newLegError(nil, model, 0, err)
}

// joinLegErrors combines every failed leg into one error, so a caller reading
// the message learns why the whole chain failed rather than only its last leg.
func joinLegErrors(legErrors []error) error {
	switch len(legErrors) {
	case 0:
		return errors.New("no models were attempted")
	case 1:
		return legErrors[0]
	default:
		return errors.Join(legErrors...)
	}
}
