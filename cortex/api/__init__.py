"""The HTTP layer.

Nothing under this package imports Celery. Queue work is handed to an
`Enqueuer` resolved through `cortex.tasks.get_enqueuer()`, exactly as the Go API
hands work to an interface and never imports River — which is what lets every
handler test run without a broker.
"""
