"""A2A communication layer: agent-to-agent messaging over the official a2a-sdk.

Package is named `a2a_comm` (NOT `a2a`) so it can never shadow the installed SDK
package. Verified API surface: see API_NOTES.md in this directory.

  registry.py  name -> port/URL map (static discovery)
  cards.py     AgentCard per role
  server.py    fire-and-forget executor + app factory + serve()
  client.py    send_message(sender, to, text)
"""
