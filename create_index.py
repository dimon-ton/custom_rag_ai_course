from pinecone_client import PineconeClient
import time

def create_rag_index():
    # สร้าง index สำหรับ RAG
    client = PineconeClient()

    index_name = "rag-documents"
    dimension = 384 # all-MiniLM-L6-v2

    # สร้าง Serverless Index
    client.create_serverless_index(
        index_name=index_name,
        dimension=dimension
    )

    # รอสร้าง Serverless index เสร็จสิ้น
    print(f"waiting for index {index_name} be ready...")
    time.sleep(10)

    # ตรวจว่า index สร้างเสร็จหรือยัง
    index = client.get_index(index_name)
    stats = index.describe_index_stats()
    print(f"Index stat: {stats}") 

    # ดูรายละเอียดของ index
    index_info = client.describe_index(index_name)
    print(f"Index info: {index_info}")

    return index


if __name__ == '__main__':
    index = create_rag_index()
    print("Serverless index created successfully")
