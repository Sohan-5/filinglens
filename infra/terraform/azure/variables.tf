variable "prefix" {
  description = "Name prefix for all resources"
  type        = string
  default     = "filinglens"
}

variable "location" {
  type    = string
  default = "eastus"
}

variable "image" {
  description = "Container image, e.g. ghcr.io/<owner>/filinglens:latest (public GHCR images need no registry credentials)"
  type        = string
}

variable "max_replicas" {
  type    = number
  default = 1
}

variable "rate_limit_per_minute" {
  type    = number
  default = 20
}

variable "redis_url" {
  description = "Optional Redis URL for shared rate limits across replicas (e.g. an Upstash free-tier database). Empty = in-memory."
  type        = string
  default     = ""
  sensitive   = true
}

variable "api_keys" {
  description = "Optional comma-separated API keys. Empty = open demo, rate-limited per IP."
  type        = string
  default     = ""
  sensitive   = true
}
