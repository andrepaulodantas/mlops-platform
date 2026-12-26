output "mlflow_bucket_name" {
  value = aws_s3_bucket.mlflow.bucket
}

output "mlflow_bucket_arn" {
  value = aws_s3_bucket.mlflow.arn
}

output "dvc_bucket_name" {
  value = aws_s3_bucket.dvc.bucket
}

output "dvc_bucket_arn" {
  value = aws_s3_bucket.dvc.arn
}
