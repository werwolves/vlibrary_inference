import redis


class redis_client():
    def __init__(self, redis_config_dict):
        host = redis_config_dict['host']
        port = redis_config_dict['port']
        db = redis_config_dict['database']
        self.redisclient = redis.Redis(host=host, port=port, db=db)

    def get_redis_client(self):
        return self.redisclient


def init(redis_config_dict):
    global redisClient
    redisClient = redis_client(redis_config_dict)
