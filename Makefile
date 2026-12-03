.PHONY: help check deploy secret status logs port-forward test bench dashboard evidencias clean

NS    ?= kserve-test
ISVC  ?= modelo-ft

help:
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  %-14s %s\n", $$1, $$2}'

check:  ## Valida el manifiesto antes de desplegar
	python3 scripts/verificar_manifiesto.py

secret:  ## Crea el Secret con el token (TOKEN=hf_xxx make secret)
	kubectl -n $(NS) create secret generic hf-secret \
	  --from-literal=hf_api_token='$(TOKEN)' --dry-run=client -o yaml | kubectl apply -f -

deploy: check  ## Aplica el InferenceService
	kubectl create namespace $(NS) --dry-run=client -o yaml | kubectl apply -f -
	kubectl apply -f k8s/InferenceService.yaml

status:  ## Estado del InferenceService y del pod
	kubectl -n $(NS) get isvc $(ISVC)
	kubectl -n $(NS) get pods -l serving.kserve.io/inferenceservice=$(ISVC)

logs:  ## Logs del contenedor del modelo
	kubectl -n $(NS) logs -l serving.kserve.io/inferenceservice=$(ISVC) -c kserve-container --tail=100 -f

port-forward:  ## Expone el servicio en localhost:8080
	kubectl -n $(NS) port-forward svc/$(ISVC)-predictor 8080:80

test:  ## Peticion de prueba al endpoint
	./scripts/test_endpoint.sh

bench:  ## Mide latencia y tokens/segundo
	python3 scripts/benchmark.py --n 5

dashboard:  ## Crea el dashboard de CPU/RAM en Google Monitoring
	gcloud monitoring dashboards create --config-from-file=monitoring/dashboard.json

evidencias:  ## Genera evidencias.md para el informe
	./scripts/recoger_evidencias.sh

clean:  ## Borra el InferenceService
	kubectl -n $(NS) delete inferenceservice $(ISVC) --ignore-not-found
