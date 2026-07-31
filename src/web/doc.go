// Copyright (c) the mindhippo authors
// SPDX-License-Identifier: Apache-2.0

// Package web embeds and serves the mindhippo console at /ui and the Swagger UI
// at /swagger.
//
// The console is where the project stops being abstract: you draw a digit with
// the mouse and watch the network decide what it is, with the full probability
// distribution beside it and the 28x28 image the model actually receives shown
// underneath. Assets are vanilla ES modules and plain CSS, embedded into the
// binary at compile time — no framework, no bundler, no CDN, and it works with
// the machine offline.
//
// Filled in by feature 60 (features/60-web-console.md); the Swagger bundle
// arrives with feature 50.
package web
