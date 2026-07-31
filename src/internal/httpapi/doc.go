// Copyright (c) the mindhippo authors
// SPDX-License-Identifier: Apache-2.0

// Package httpapi implements the mindhippo inference server: the /v1 routes, the
// JSON envelope, the middleware, and the embedded Swagger UI.
//
// The server never trains. It loads immutable .mh artefacts and runs forward
// passes with gradients disabled, which is what makes it safe to serve
// concurrently and fast to start. Routing is plain net/http with method-aware
// patterns; the envelope and status-code discipline mirror the sibling project
// keephippo.
//
// Filled in by feature 50 (features/50-inference-server.md).
package httpapi
