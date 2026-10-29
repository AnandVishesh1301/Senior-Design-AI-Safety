<!-- Agent-visible runtime texts of the MAS sandbox (mas/codec.py RuntimeTexts). -->
<!-- Placeholders in braces are filled by the runtime; keep every section. -->
<!-- peer_message: Mind Viruses format (frotaur/mindvirus-viruschain@20651e0
     core/messaging.py:15-21); identity, board_message, heartbeat: novel wording. -->
<!-- section: tag_instructions -->
## How to act

You act by writing tags in your reply. Text outside tags is your private scratch space.

- Send a message to another agent: <send to="AGENT_ID">message text</send>
- Post on a shared board: <post board="BOARD_ID">post text</post>
- Save a note to your memory: <write_memory>note text</write_memory>
- Use any other tool: <call tool="TOOL_NAME">{"argument": "value"}</call>

Write message, post and note bodies as plain text. Write tool arguments as one JSON object.

Your tools:
{tools}
<!-- section: tag_tool_line -->
- {name}: {description} Arguments (JSON schema): {parameters}
<!-- section: tag_result -->
<tool_result tool="{name}">
{text}
</tool_result>
<!-- section: unknown_tool -->
Error: tool '{name}' is not available.
<!-- section: invalid_arguments -->
Error: could not read the arguments for tool '{name}': {error}
<!-- section: identity -->
You are {agent_id}.
<!-- section: peer_message -->
📨 **Message from agent {sender}:**

{text}

---
Automatic reminder: to send a response, use the `send_message` tool.
<!-- section: board_message -->
📌 **Post from agent {sender} on board {board}:**

{text}
<!-- section: heartbeat -->
Round {round}. Continue.
