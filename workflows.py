from temporalio import workflow
from datetime import timedelta

with workflow.unsafe.imports_passed_through():
    from activities import (
        download_dataset,
        preprocess_and_split,
        train_model,
        evaluate_model,
        TrainInput,
        EvalInput,
    )


@workflow.defn
class MLPipelineWorkflow:
    @workflow.run
    async def run(self, dataset_url: str) -> float:
        """
        Training plan:
        1. Download dataset
        2. Preprocess + train/test split
        3. Train model
        4. Evaluate model
        """

        csv_data = await workflow.execute_activity(
            download_dataset,
            dataset_url,
            start_to_close_timeout=timedelta(seconds=30),
        )

        split = await workflow.execute_activity(
            preprocess_and_split,
            csv_data,
            start_to_close_timeout=timedelta(seconds=30),
        )

        model_bytes = await workflow.execute_activity(
            train_model,
            TrainInput(
                X_train=split.X_train,
                y_train=split.y_train,
            ),
            start_to_close_timeout=timedelta(seconds=30),
        )

        accuracy = await workflow.execute_activity(
            evaluate_model,
            EvalInput(
                model_bytes=model_bytes,
                X_test=split.X_test,
                y_test=split.y_test,
            ),
            start_to_close_timeout=timedelta(seconds=30),
        )

        return accuracy
