terraform {
  required_version = ">= 1.6"
  required_providers {
    azurerm = {
      source  = "hashicorp/azurerm"
      version = "~> 4.0"
    }
    random = {
      source  = "hashicorp/random"
      version = "~> 3.6"
    }
  }
}

provider "azurerm" {
  features {}
  # subscription comes from ARM_SUBSCRIPTION_ID or `az login`
}

locals {
  tags = { project = "filinglens", managed_by = "terraform" }
}

resource "azurerm_resource_group" "rg" {
  name     = "${var.prefix}-rg"
  location = var.location
  tags     = local.tags
}

resource "azurerm_log_analytics_workspace" "logs" {
  name                = "${var.prefix}-logs"
  location            = azurerm_resource_group.rg.location
  resource_group_name = azurerm_resource_group.rg.name
  sku                 = "PerGB2018"
  retention_in_days   = 30
  daily_quota_gb      = 0.1 # hard cap on log ingestion to stay inside the free allowance
  tags                = local.tags
}

# Managed storage for eval run logs and corpus snapshots.
resource "azurerm_storage_account" "artifacts" {
  name                            = substr(replace("${var.prefix}art${random_string.sfx.result}", "-", ""), 0, 24)
  resource_group_name             = azurerm_resource_group.rg.name
  location                        = azurerm_resource_group.rg.location
  account_tier                    = "Standard"
  account_replication_type        = "LRS"
  min_tls_version                 = "TLS1_2"
  allow_nested_items_to_be_public = false
  tags                            = local.tags
}

resource "azurerm_storage_container" "evals" {
  name                  = "eval-runs"
  storage_account_id    = azurerm_storage_account.artifacts.id
  container_access_type = "private"
}

resource "random_string" "sfx" {
  length  = 6
  upper   = false
  special = false
}

resource "azurerm_container_app_environment" "env" {
  name                       = "${var.prefix}-env"
  location                   = azurerm_resource_group.rg.location
  resource_group_name        = azurerm_resource_group.rg.name
  log_analytics_workspace_id = azurerm_log_analytics_workspace.logs.id
  tags                       = local.tags
}

resource "azurerm_container_app" "api" {
  name                         = "${var.prefix}-api"
  container_app_environment_id = azurerm_container_app_environment.env.id
  resource_group_name          = azurerm_resource_group.rg.name
  revision_mode                = "Single"
  tags                         = local.tags

  dynamic "secret" {
    for_each = var.api_keys == "" ? [] : [1]
    content {
      name  = "api-keys"
      value = var.api_keys
    }
  }

  template {
    min_replicas = 0 # scale to zero when idle: stays within the Container Apps monthly free grant
    max_replicas = var.max_replicas

    container {
      name   = "api"
      image  = var.image
      cpu    = 1.0
      memory = "2Gi"

      env {
        name  = "FILINGLENS_LLM_PROVIDER"
        value = "extractive"
      }
      env {
        name  = "FILINGLENS_DAILY_COST_BUDGET_USD"
        value = "0"
      }
      env {
        name  = "FILINGLENS_RATE_LIMIT_PER_MINUTE"
        value = tostring(var.rate_limit_per_minute)
      }
      env {
        name  = "FILINGLENS_RATE_LIMIT_BACKEND"
        value = var.redis_url == "" ? "memory" : "redis"
      }
      env {
        name  = "FILINGLENS_REDIS_URL"
        value = var.redis_url
      }
      dynamic "env" {
        for_each = var.api_keys == "" ? [] : [1]
        content {
          name        = "FILINGLENS_API_KEYS"
          secret_name = "api-keys"
        }
      }

      liveness_probe {
        transport = "HTTP"
        port      = 8000
        path      = "/healthz"
      }
      readiness_probe {
        transport = "HTTP"
        port      = 8000
        path      = "/readyz"
      }
    }

    http_scale_rule {
      name                = "http"
      concurrent_requests = "20"
    }
  }

  ingress {
    external_enabled = true
    target_port      = 8000
    transport        = "auto"
    traffic_weight {
      percentage      = 100
      latest_revision = true
    }
  }
}
