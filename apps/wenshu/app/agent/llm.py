import os

from langchain.chat_models import init_chat_model

from app.conf.app_config import app_config

llm = init_chat_model(model=app_config.llm.model_name,
                      model_provider="openai",
                      api_key= os.getenv("DASHSCOPE_API_KEY"),
                      base_url= app_config.llm.base_url,
                      temperature=0)


if __name__ == '__main__':
    for chunk in llm.stream("What is the meaning of life?,中文输出"):
        print(chunk.text)
