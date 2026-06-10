class SessionMemory:

    def __init__(self):

        self.memory = {}

    def add_message(
        self,
        session_id,
        role,
        content
    ):

        if session_id not in self.memory:

            self.memory[session_id] = []

        self.memory[session_id].append(
            {
                "role": role,
                "content": content
            }
        )

        if len(
            self.memory[session_id]
        ) > 20:

            self.memory[session_id] = (
                self.memory[session_id][-20:]
            )

    def get_history(
        self,
        session_id
    ):

        return self.memory.get(
            session_id,
            []
        )


memory_store = SessionMemory()