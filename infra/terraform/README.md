# Terraform

This directory provisions the AWS foundation for the MLOps platform:

- VPC with public and private subnets
- EKS cluster with CPU and GPU managed node groups
- ECR repositories for the inference API and training worker
- S3 buckets for MLflow and DVC artifacts
- IRSA roles that grant the platform service account access to those buckets

Remote state is configured per environment under `environments/staging` and `environments/prod`.

```bash
terraform -chdir=infra/terraform/environments/staging init
terraform -chdir=infra/terraform/environments/staging plan
```

CI validates the configuration with `terraform init -backend=false` so no AWS credentials are required for pull requests.
