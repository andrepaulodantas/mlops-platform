locals {
  oidc_provider = replace(var.oidc_issuer_url, "https://", "")
}

data "aws_iam_policy_document" "assume" {
  statement {
    actions = ["sts:AssumeRoleWithWebIdentity"]
    principals {
      type        = "Federated"
      identifiers = [var.oidc_provider_arn]
    }
    condition {
      test     = "StringEquals"
      variable = "${local.oidc_provider}:sub"
      values   = ["system:serviceaccount:${var.namespace}:${var.service_account}"]
    }
    condition {
      test     = "StringEquals"
      variable = "${local.oidc_provider}:aud"
      values   = ["sts.amazonaws.com"]
    }
  }
}

resource "aws_iam_role" "this" {
  name               = var.role_name
  assume_role_policy = data.aws_iam_policy_document.assume.json
  tags               = var.tags
}

data "aws_iam_policy_document" "artifacts" {
  statement {
    sid = "ListBuckets"
    actions = [
      "s3:ListBucket",
      "s3:GetBucketLocation",
    ]
    resources = [
      var.mlflow_bucket_arn,
      var.dvc_bucket_arn,
    ]
  }

  statement {
    sid = "ObjectAccess"
    actions = [
      "s3:GetObject",
      "s3:PutObject",
      "s3:DeleteObject",
    ]
    resources = [
      "${var.mlflow_bucket_arn}/*",
      "${var.dvc_bucket_arn}/*",
    ]
  }
}

resource "aws_iam_policy" "artifacts" {
  name   = "${var.role_name}-artifacts"
  policy = data.aws_iam_policy_document.artifacts.json
  tags   = var.tags
}

resource "aws_iam_role_policy_attachment" "artifacts" {
  role       = aws_iam_role.this.name
  policy_arn = aws_iam_policy.artifacts.arn
}
