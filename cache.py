"""Optional Redis cache; fail open when cache is unavailable."""
import hashlib
import json
import os
from redis import Redis
from redis.exceptions import RedisError

class PredictionCache:
    def __init__(self):
        self.client = Redis.from_url(os.getenv("REDIS_URL","redis://localhost:6379/0"),
            socket_timeout=.2,socket_connect_timeout=.2,decode_responses=True)
    def key(self, version, features):
        payload = json.dumps([version,features],separators=(",",":"),allow_nan=False)
        return "aether:v1:"+hashlib.sha256(payload.encode()).hexdigest()
    def get(self,key):
        try:
            value = self.client.get(key)
            return json.loads(value) if value is not None else None
        except (RedisError, ValueError):
            return None
    def put(self,key,value):
        try:
            self.client.set(key,json.dumps(value),ex=60)
        except RedisError:
            pass
