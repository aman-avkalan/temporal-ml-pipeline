import asyncio
from temporalio.client import Client
from workflows import MLPipelineWorkflow


async def main():
    client = await Client.connect("localhost:7233")

    # Small public dataset (binary classification)
    dataset_url = (
        "https://raw.githubusercontent.com/jbrownlee/Datasets/master/"
        "pima-indians-diabetes.data.csv"
    )

    # Add header since dataset has none
    dataset_url = (
        "https://raw.githubusercontent.com/plotly/datasets/master/"
        "diabetes.csv"
    )

    result = await client.execute_workflow(
        MLPipelineWorkflow.run,
        dataset_url,
        id="ml-pipeline-workflow",
        task_queue="ml-pipeline-task-queue",
    )

    print(f"Final model accuracy: {result}")


if __name__ == "__main__":
    asyncio.run(main())
