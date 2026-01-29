import asyncio
from temporalio.client import Client
from temporalio.worker import Worker

from workflows import MLPipelineWorkflow
from activities import (
    download_dataset,
    preprocess_and_split,
    train_model,
    evaluate_model,
)


async def main():
    client = await Client.connect("localhost:7233")

    worker = Worker(
        client,
        task_queue="ml-pipeline-task-queue",
        workflows=[MLPipelineWorkflow],
        activities=[
            download_dataset,
            preprocess_and_split,
            train_model,
            evaluate_model,
        ],
    )

    print("Worker started...")
    await worker.run()


if __name__ == "__main__":
    asyncio.run(main())
