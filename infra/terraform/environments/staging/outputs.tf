output "cluster_name" {
  value = module.eks.cluster_name
}

output "cluster_endpoint" {
  value = module.eks.cluster_endpoint
}

output "ecr_repository_urls" {
  value = module.ecr.repository_urls
}

output "mlflow_bucket_name" {
  value = module.s3.mlflow_bucket_name
}

output "dvc_bucket_name" {
  value = module.s3.dvc_bucket_name
}

output "irsa_role_arn" {
  value = module.irsa.role_arn
}
