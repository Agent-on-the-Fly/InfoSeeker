from typing import Sequence
from datetime import datetime
from autogen_agentchat.agents import BaseChatAgent
from autogen_agentchat.messages import BaseChatMessage
from autogen_agentchat.base import Response
from autogen_core import CancellationToken


class WorkerAgentWrapper:
    """Wrapper for existing worker agents with session state tracking"""

    def __init__(self, agent: BaseChatAgent, agent_id: str):
        self.agent = agent  # SearchAgent, CodeAgent, FileSurfer, or MediaAgent
        self.agent_id = agent_id
        self.created_at = datetime.now()
        self.last_used = datetime.now()
        self.is_busy = False
        self.task_count = 0

    async def execute(
        self,
        messages: Sequence[BaseChatMessage],
        cancellation_token: CancellationToken
    ) -> Response:
        """Execute task and update metadata"""
        self.is_busy = True
        self.task_count += 1
        self.last_used = datetime.now()

        try:
            # Use streaming pattern like notebook tutorial
            # Collect all responses and return the final one
            final_response = None
            async for message in self.agent.on_messages_stream(messages, cancellation_token):
                if isinstance(message, Response):
                    final_response = message

            if final_response is None:
                raise AssertionError("on_messages_stream should have returned at least one Response")

            return final_response
        finally:
            self.is_busy = False

    async def cleanup(self) -> None:
        """Cleanup agent resources"""
        if hasattr(self.agent, 'close'):
            await self.agent.close()
