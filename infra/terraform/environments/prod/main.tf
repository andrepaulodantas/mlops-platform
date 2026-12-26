locals {
  name = "${var.project}-${var.environment}"
  tags = {
    Project     = var.project
    Environment = var.environment
    ManagedBy   = "terraform"
  }
}

data "aws_availability_zones" "available" {
  state = "available"
}

module "vpc" {
  source     = "../../modules/vpc"
  name       = local.name
  cidr_block = "10.50.0.0/16"
  azs        = slice(data.aws_availability_zones.available.names, 0, 3)
  tags       = local.tags
}

module "eks" {
  source             = "../../modules/eks"
  cluster_name       = local.name
  vpc_id             = module.vpc.vpc_id
  private_subnet_ids = module.vpc.private_subnet_ids
  cpu_instance_types = ["m6i.xlarge"]
  cpu_desired_size   = 3
  gpu_desired_size   = 1
  tags               = local.tags
}

module "ecr" {
  source       = "../../modules/ecr"
  repositories = ["${local.name}-api", "${local.name}-train"]
  tags         = local.tags
}

module "s3" {
  source        = "../../modules/s3_mlflow"
  name_prefix   = local.name
  force_destroy = false
  tags          = local.tags
}

module "irsa" {
  source            = "../../modules/iam_irsa"
  role_name         = "${local.name}-irsa"
  oidc_provider_arn = module.eks.oidc_provider_arn
  oidc_issuer_url   = module.eks.oidc_issuer_url
  mlflow_bucket_arn = module.s3.mlflow_bucket_arn
  dvc_bucket_arn    = module.s3.dvc_bucket_arn
  tags              = local.tags
}
