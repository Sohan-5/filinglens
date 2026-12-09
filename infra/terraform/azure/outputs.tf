output "url" {
  description = "Public URL of the API and web UI"
  value       = "https://${azurerm_container_app.api.ingress[0].fqdn}"
}

output "artifacts_storage_account" {
  value = azurerm_storage_account.artifacts.name
}
