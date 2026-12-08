# GLM Coding Plan regions

`glm-acp-agent` 1.19.0 already sends model traffic to `ACP_GLM_BASE_URL` and quota traffic to `api.z.ai`, `open.bigmodel.cn`, or `dev.bigmodel.cn`. Web Search MCP, Web Reader MCP, and Vision MCP did not follow that choice: the web tools were fixed on `api.z.ai`, and Vision always set `Z_AI_MODE=ZAI`.

This patch adds an explicit region. It does not add a pay-as-you-go client and it does not retry the other region when a request fails.

## Official endpoints

Checked against the vendor docs on 2026-12-08. Hosts are not inferred by string replacement.

| | China | Z.ai |
| --- | --- | --- |
| Region value | `ACP_GLM_REGION=cn` | `ACP_GLM_REGION=global` (default) |
| Model | `https://open.bigmodel.cn/api/coding/paas/v4` | `https://api.z.ai/api/coding/paas/v4` |
| Quota | `https://open.bigmodel.cn/api/monitor/usage/quota/limit` | `https://api.z.ai/api/monitor/usage/quota/limit` |
| Web search MCP | `https://open.bigmodel.cn/api/mcp/web_search_prime/mcp` | `https://api.z.ai/api/mcp/web_search_prime/mcp` |
| Web reader MCP | `https://open.bigmodel.cn/api/mcp/web_reader/mcp` | `https://api.z.ai/api/mcp/web_reader/mcp` |
| Vision | local `@z_ai/mcp-server`, `Z_AI_MODE=ZHIPU` | local `@z_ai/mcp-server`, `Z_AI_MODE=ZAI` |

Sources:

- https://docs.bigmodel.cn/cn/coding-plan/quick-start
- https://docs.bigmodel.cn/cn/coding-plan/mcp/search-mcp-server
- https://docs.bigmodel.cn/cn/coding-plan/mcp/reader-mcp-server
- https://docs.bigmodel.cn/cn/coding-plan/mcp/vision-mcp-server
- https://docs.z.ai/devpack/quick-start
- https://docs.z.ai/devpack/mcp/search-mcp-server
- https://docs.z.ai/devpack/mcp/reader-mcp-server
- https://docs.z.ai/devpack/mcp/vision-mcp-server

Zread is documented by Z.AI and is left disabled. It is not called.

`/api/paas/v4` without `/coding/` is the metered API. Setting it as `ACP_GLM_BASE_URL` throws. The agent does not continue on the Coding Plan URL after that refusal.

## Isolation

Give each provider instance its own values:

- `Z_AI_API_KEY`
- `ACP_GLM_REGION`
- `ACP_GLM_INSTANCE_ID` or `XDG_CONFIG_HOME` and `ACP_GLM_SESSION_DIR`

The credentials file and the default session directory include `ACP_GLM_INSTANCE_ID` when it is set. Client-supplied stdio MCP processes do not inherit `Z_AI_API_KEY` unless that MCP server sets the variable itself. Vision MCP receives the key because it is the official vision server, and only with the mode for the selected region.

A loopback `ACP_GLM_BASE_URL` is for a local mock. Web and vision tools stay off in that mode unless their endpoints are also loopback, or vision is explicitly allowed. The key is not sent to the public MCP hosts while the model call is pointed at a mock.

Logs replace the live API key and `Bearer` tokens with `****` before stderr output.

## LunaCode

Use two Local ACP command instances. Do not put both keys in one process.

```text
command: glm-acp-agent
ACP_GLM_REGION=cn
ACP_GLM_INSTANCE_ID=glm-cn
ACP_GLM_SESSION_DIR=<private-dir>/glm-cn/sessions
XDG_CONFIG_HOME=<private-dir>/glm-cn/config
Z_AI_API_KEY=<china coding plan key>
```

The global instance uses `ACP_GLM_REGION=global` and a Z.ai key, with a different instance id and directories. Model ids stay on `ACP_GLM_MODEL` and `ACP_GLM_AVAILABLE_MODELS`. The built-in advertised list is unchanged.

This repository is Apache-2.0. Copyright remains with the upstream authors; this region patch is offered under the same license.
