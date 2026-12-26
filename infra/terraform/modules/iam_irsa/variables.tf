variable "role_name" {
  type = string
}

variable "oidc_provider_arn" {
  type = string
}

variable "oidc_issuer_url" {
  type = string
}

variable "namespace" {
  type    = string
  default = "mlops-platform"
}

variable "service_account" {
  type    = string
  default = "mlops-platform"
}

variable "mlflow_bucket_arn" {
  type = string
}

variable "dvc_bucket_arn" {
  type = string
}

variable "tags" {
  type    = map(string)
  default = {}
}
