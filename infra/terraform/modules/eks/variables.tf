variable "cluster_name" {
  type = string
}

variable "cluster_version" {
  type    = string
  default = "1.30"
}

variable "vpc_id" {
  type = string
}

variable "private_subnet_ids" {
  type = list(string)
}

variable "cpu_instance_types" {
  type    = list(string)
  default = ["m6i.large"]
}

variable "gpu_instance_types" {
  type    = list(string)
  default = ["g4dn.xlarge"]
}

variable "cpu_desired_size" {
  type    = number
  default = 2
}

variable "gpu_desired_size" {
  type    = number
  default = 0
}

variable "tags" {
  type    = map(string)
  default = {}
}
