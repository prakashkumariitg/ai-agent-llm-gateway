# 1. Hand-write the agent loop and gateway core

Date: 2026-12-10
Status: accepted

## Context
Frameworks (LangGraph, LiteLLM) would be faster to start, but interviewers will ask how the agent loop,
fallback and rate limiting work, and may ask me to change them live.

## Decision
Write the agent loop, provider fallback, token-bucket rate limiter, confirmation gate and cost tracking myself.
Use LiteLLM or LangGraph only as a baseline to compare against.

## Consequences
More code to own and test. In return I can explain and modify every part, and keep dependencies minimal and pinned.
