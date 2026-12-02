terraform {
  required_version = ">= 1.6"
  required_providers {
    aws = {
      source = "hashicorp/aws"
      version = "~> 5.0"
    }
  }
}
variable "region" {
  type = string
  default = "ap-south-1"
}
provider "aws" {
  region = var.region
}
resource "aws_ecr_repository" "aether" {
  name = "aether-inference"
  image_tag_mutability = "IMMUTABLE"
  image_scanning_configuration {
    scan_on_push = true
  }
}
output "repository_url" {
  value = aws_ecr_repository.aether.repository_url
}
