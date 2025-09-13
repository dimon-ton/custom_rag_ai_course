from dotenv import load_dotenv
import os
from pinecone import Pinecone, ServerlessSpec, CloudProvider, AwsRegion

load_dotenv()

class PineconeClient:
    def __init__(self):
        self.api_key = os.getenv("PINECONE_API_KEY")

        if not self.api_key:
            raise ValueError("Pinecone API KEY not found")
        
        # init Pinecone client
        self.pc = Pinecone(api_key=self.api_key)

        print("Pinecone client init")

    def list_indexes(self):
        # แสดง index ทั้งหมด
        indexes = self.pc.list_indexes()
        return [index.name for index in indexes]

    def create_serverless_index(self, index_name, dimension=384):
        # สร้าง serverless index และ เช็คว่า index มีอยู่หรือยัง
        if index_name not in self.list_indexes():
            self.pc.create_index(
                name=index_name,
                dimension=dimension,
                metric='cosine',
                spec=ServerlessSpec(
                    cloud=CloudProvider.AWS,
                    region=AwsRegion.US_EAST_1
                )
            )

            print(f"Created serverless index: {index_name}")
        else:
            print(f"index {index_name} already exist")

    def get_index(self, index_name):
        # ดึง index ที่มีอยู่
        return self.pc.Index(index_name)
    

    def delete_index(self, index_name):
        # ลบ index ที่มีอยู่
        if index_name in self.list_indexes():
            self.pc.delete_index(index_name)
            print(f"Deleted index: {index_name}")


    def describe_index(self, index_name):
        # อธิบายข้อมูลของ index ที่มีอยู่
        return self.pc.describe_index(index_name)
    
if __name__ == '__main__':
    client = PineconeClient()
    print("Available indexes:", client.list_indexes())