import os
from openai import OpenAI
from .Model import Model


class DeepSeek(Model):
    def __init__(self, config):
        super().__init__(config)
        api_keys = config["api_key_info"]["api_keys"]
        api_pos = int(config["api_key_info"]["api_key_use"])
        assert (0 <= api_pos < len(api_keys)), "Please enter a valid API key to use"
        api_key = api_keys[api_pos]
        if isinstance(api_key, str) and api_key.startswith("env:"):
            env_name = api_key.split(":", 1)[1]
            api_key = os.environ.get(env_name)
            assert api_key, f"Please set the {env_name} environment variable"

        params = config["params"]
        self.max_output_tokens = int(params["max_output_tokens"])
        self.base_url = params.get("base_url", "https://api.deepseek.com")
        self.stream = bool(params.get("stream", False))
        self.reasoning_effort = params.get("reasoning_effort")
        self.thinking = params.get("thinking")
        self.client = OpenAI(api_key=api_key, base_url=self.base_url)

    def query(self, msg):
        request = {
            "model": self.name,
            "temperature": self.temperature,
            "max_tokens": self.max_output_tokens,
            "stream": self.stream,
            "messages": [
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": msg},
            ],
        }
        if self.reasoning_effort:
            request["reasoning_effort"] = self.reasoning_effort
        if self.thinking:
            request["extra_body"] = {"thinking": self.thinking}

        try:
            completion = self.client.chat.completions.create(**request)
            response = completion.choices[0].message.content
        except Exception as e:
            print(e)
            response = ""

        return response
