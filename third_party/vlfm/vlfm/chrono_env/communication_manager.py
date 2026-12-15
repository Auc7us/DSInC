import random


class FusedFeatureExchangeManager:
    def __init__(self, drop_probability: float = 0.0, seed: int = 0, found_only: bool = False):
        if not 0.0 <= float(drop_probability) <= 1.0:
            raise ValueError("drop_probability must be in [0, 1]")
        self.buffers = {}
        self.drop_probability = float(drop_probability)
        self._rng = random.Random(int(seed))
        # Ablation: deliver only category-only found-messages. Every descriptor-bearing channel
        # (features, intents, status, views) is cut, as if each such packet were dropped.
        self.found_only = bool(found_only)
        self.packets_attempted = 0
        self.packets_dropped = 0
        self.packet_deliveries = 0
        # Frontier-intent packets (appearance coordination) share the drop model but are
        # buffered and counted separately so feature-exchange stats stay comparable.
        self.intent_buffers = {}
        self.intents_attempted = 0
        self.intents_dropped = 0
        self.intent_deliveries = 0
        # Candidate-hold status packets: same drop model, separate buffers and counts.
        self.status_buffers = {}
        self.status_attempted = 0
        self.status_dropped = 0
        # Stop-veto view packets: one (descriptor, target-detected flag) per robot step.
        self.view_buffers = {}
        self.views_attempted = 0
        self.views_dropped = 0
        # Multi-object "target found" packets: the category index only, no position.
        self.found_buffers = {}
        self.found_attempted = 0
        self.found_dropped = 0

    def register_agent(self, agent_id: int):
        if agent_id in self.buffers:
            raise ValueError(f"agent {agent_id} already registered")
        self.buffers[agent_id] = []
        self.intent_buffers[agent_id] = []
        self.status_buffers[agent_id] = []
        self.view_buffers[agent_id] = []
        self.found_buffers[agent_id] = []

    def push_found(self, sender_id: int, msg):
        self.found_attempted += 1
        if self.drop_probability > 0.0 and self._rng.random() < self.drop_probability:
            self.found_dropped += 1
            return False
        for aid, buf in self.found_buffers.items():
            if aid != sender_id:
                buf.append(msg)
        return True

    def retrieve_found(self, receiver_id: int):
        msgs = list(self.found_buffers.get(receiver_id, []))
        self.found_buffers[receiver_id] = []
        return msgs

    def push_view(self, sender_id: int, view):
        self.views_attempted += 1
        if self.found_only:
            self.views_dropped += 1
            return False
        if self.drop_probability > 0.0 and self._rng.random() < self.drop_probability:
            self.views_dropped += 1
            return False
        for aid, buf in self.view_buffers.items():
            if aid != sender_id:
                buf.append(view)
        return True

    def retrieve_views(self, receiver_id: int):
        views = list(self.view_buffers.get(receiver_id, []))
        self.view_buffers[receiver_id] = []
        return views

    def push_status(self, sender_id: int, status):
        self.status_attempted += 1
        if self.found_only:
            self.status_dropped += 1
            return False
        if self.drop_probability > 0.0 and self._rng.random() < self.drop_probability:
            self.status_dropped += 1
            return False
        for aid, buf in self.status_buffers.items():
            if aid != sender_id:
                buf.append(status)
        return True

    def retrieve_status(self, receiver_id: int):
        statuses = list(self.status_buffers.get(receiver_id, []))
        self.status_buffers[receiver_id] = []
        return statuses

    def push_intent(self, sender_id: int, intent):
        self.intents_attempted += 1
        if self.found_only:
            self.intents_dropped += 1
            return False
        if self.drop_probability > 0.0 and self._rng.random() < self.drop_probability:
            self.intents_dropped += 1
            return False
        for aid, buf in self.intent_buffers.items():
            if aid != sender_id:
                buf.append(intent)
                self.intent_deliveries += 1
        return True

    def retrieve_intents(self, receiver_id: int):
        intents = list(self.intent_buffers.get(receiver_id, []))
        self.intent_buffers[receiver_id] = []
        return intents

    def push(self, sender_id: int, feat):
        self.packets_attempted += 1
        if self.found_only:
            self.packets_dropped += 1
            return False
        if self.drop_probability > 0.0 and self._rng.random() < self.drop_probability:
            self.packets_dropped += 1
            return False
        for aid, buf in self.buffers.items():
            if aid != sender_id:
                buf.append(feat)
                self.packet_deliveries += 1
        return True

    def retrieve(self, receiver_id: int):
        feats = list(self.buffers.get(receiver_id, []))
        self.buffers[receiver_id] = []
        return feats

    def reset(self, seed=None):
        for agent_id in self.buffers:
            self.buffers[agent_id] = []
        for agent_id in self.intent_buffers:
            self.intent_buffers[agent_id] = []
        for agent_id in self.status_buffers:
            self.status_buffers[agent_id] = []
        for agent_id in getattr(self, "view_buffers", {}):
            self.view_buffers[agent_id] = []
        for agent_id in getattr(self, "found_buffers", {}):
            self.found_buffers[agent_id] = []
        self.found_attempted = 0
        self.found_dropped = 0
        self.views_attempted = 0
        self.views_dropped = 0
        self.status_attempted = 0
        self.status_dropped = 0
        self.intents_attempted = 0
        self.intents_dropped = 0
        self.intent_deliveries = 0
        if seed is not None:
            self._rng.seed(int(seed))
        self.packets_attempted = 0
        self.packets_dropped = 0
        self.packet_deliveries = 0

    def stats(self):
        return {
            "attempted": self.packets_attempted,
            "dropped": self.packets_dropped,
            "deliveries": self.packet_deliveries,
            "intents_attempted": self.intents_attempted,
            "intents_dropped": self.intents_dropped,
            "intent_deliveries": self.intent_deliveries,
            "status_attempted": self.status_attempted,
            "status_dropped": self.status_dropped,
        }
