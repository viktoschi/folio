-- A fifth provider next to Anthropic, MiniMax and Codex: any endpoint that
-- speaks the OpenAI `chat/completions` shape (a self-hosted vLLM, an internal
-- gateway, api.openai.com). The endpoint itself is an operator setting
-- (OPENAI_BASE_URL), never a per-user one, so a stored key cannot redirect a
-- run somewhere else than the operator pointed it.
-- The provider column carries a CHECK constraint from migration 064; it has to
-- be replaced, because a constraint cannot be extended in place.
ALTER TABLE assistant_provider_credentials
  DROP CONSTRAINT IF EXISTS assistant_provider_credentials_provider_check;

ALTER TABLE assistant_provider_credentials
  ADD CONSTRAINT assistant_provider_credentials_provider_check
  CHECK (provider IN ('minimax', 'anthropic', 'codex', 'openai'));
