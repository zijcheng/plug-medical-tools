# From Claude, on a phone

[plug-medical-tools](../README.md). The commands here need [the package](../README.md#install-the-package), in its folder; the app for a
laptop does not bring them.

The same tools and the same guard with Claude in the place of MedGemma: the Claude app on a phone, the desktop app or
claude.ai calls your classifier through a connector (an MCP server).

```bash
pip install -e ".[mcp]"
medgemma-tools serve --tool tool.yaml --public-url https://the-address-of-your-machine
```

`tool.yaml` is a card of yours, [calibrated](../README.md#command-line). From Python: `from medgemma_tools.mcp_server import serve`,
then `serve([classify_pneumonia], public_url=...)`.

1. **An address on the internet.** Claude's servers call the connector, not the phone, so your machine needs an
   address they can reach, over https: a tunnel to it (`cloudflared tunnel --url http://localhost:8000`, ngrok), or a
   host that has one. Start the tunnel first and give its address to `--public-url`.
2. **The connector.** `serve` prints its address. Add it to Claude as a custom connector on claude.ai or in the
   desktop app (Settings, Connectors); the phone app then has it too.
3. **A case.** Ask Claude to read an image. A button appears in the conversation: choose the image, and Claude calls
   the tool and hands in its decision. The result card appears in the conversation too. Where the app draws no button,
   Claude gives you the address of a page that does the same.

Claude gets three kinds of tool: `new_case`, yours, and `submit_decision`.

- **The image goes through the button, not the attachment.** An image attached in the chat does not reach a tool:
  Claude hands attachments only to connectors of its directory, not to one you add by its address. From the button it
  goes to your server and no further: Claude is told the numbers, not shown the picture. It is held in memory, never
  written to a file, and dropped when the case is decided. A small copy for the result card stays until the case is
  forgotten, and with a tool that marks lesions so does the image with the marks drawn in (at most 1,024 pixels a side),
  for the page of the case. `--show-image` sends Claude a copy to look at, as the agent shows MedGemma the image; the
  picture then leaves your machine.
- **A tool that marks lesions is called first.** With [such a tool](../README.md#a-tool-that-marks-where-to-look) among yours, the
  server answers no other tool of a case before it: Claude is told so, and a call out of turn gets an error that names the tool
  to call. Claude is told the marks in numbers (kind, place, probability, interval, certain or possible). With `--show-image` it
  is also sent the image with the marks drawn in; without it Claude is sent no picture. The page of the case shows that
  picture; the card in the conversation lists the marks without it.
- **The guard is the agent's.** A case goes out only when Claude's decision and the limits agree. The first decision
  on a case is final, and a tool asked twice gives its first answer again, so asking again changes nothing.
- **The key in the address is the only lock.** Whoever has the connector's address can run the tools. A new key is
  made at every start; set `MEDGEMMA_TOOLS_MCP_KEY` (16 characters or more) to keep one. A case and its page are
  forgotten an hour after the case began.
- **What Claude writes in the chat is Claude's.** The server decides what `submit_decision` returns and what the page
  shows, and that is the outcome that counts.

It has been run against the MCP client of the `mcp` package, and the button and the card against the host side of the
MCP Apps library in a browser the size of a phone; not yet from the Claude apps themselves. It needs Python 3.10 or
newer and version 2 of `mcp`.
