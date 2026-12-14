# import asyncio
# from typing import Optional
#
# from langchain_huggingface import HuggingFaceEndpointEmbeddings
# from app.conf.app_config import EmbeddingConfig, app_config
#
# class EmbeddingClientManager:
#     def __init__(self, config: EmbeddingConfig):
#         self.client: Optional[HuggingFaceEndpointEmbeddings] = None
#         self.config = config
#
#     def _get_url(self):
#         return f"http://{self.config.host}:{self.config.port}"
#
#     def init(self):
#         self.client = HuggingFaceEndpointEmbeddings(
#             model="sentence-transformers/all-mpnet-base-v2"
#         )
#
# embedding_client_manager = EmbeddingClientManager(app_config.embedding)
#
# if __name__ == '__main__':
#     embedding_client_manager.init()
#     client = embedding_client_manager.client
#
#     async def test():
#         assert client is not None
#
#         text = "What is deep learning?"
#         query_result = await client.aembed_query(text)
#
#         print(query_result[:3])
#
#     asyncio.run(test())
#


import asyncio
from typing import Optional, List

import httpx
from langchain_core.embeddings import Embeddings

from app.conf.app_config import EmbeddingConfig, app_config


class TEIEmbeddings(Embeddings):
    def __init__(self, base_url: str, timeout: float = 60.0):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        response = httpx.post(
            f"{self.base_url}/embed",
            json={"inputs": texts},
            timeout=self.timeout,
        )
        response.raise_for_status()
        return response.json()

    def embed_query(self, text: str) -> List[float]:
        return self.embed_documents([text])[0]

    async def aembed_documents(self, texts: List[str]) -> List[List[float]]:
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            response = await client.post(
                f"{self.base_url}/embed",
                json={"inputs": texts},
            )
            response.raise_for_status()
            return response.json()

    async def aembed_query(self, text: str) -> List[float]:
        result = await self.aembed_documents([text])
        return result[0]


class EmbeddingClientManager:
    def __init__(self, config: EmbeddingConfig):
        self.client: Optional[TEIEmbeddings] = None
        self.config = config

    def _get_url(self):
        return f"http://{self.config.host}:{self.config.port}"

    def init(self):
        self.client = TEIEmbeddings(
            base_url=self._get_url()
        )


embedding_client_manager = EmbeddingClientManager(app_config.embedding)


if __name__ == "__main__":
    embedding_client_manager.init()
    client = embedding_client_manager.client

    async def test():
        assert client is not None

        text = "What is deep learning?"
        query_result = await client.aembed_query(text)

        print(query_result[:3])

    asyncio.run(test())