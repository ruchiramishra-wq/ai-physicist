from phoenix.otel import register

from openinference.instrumentation.langchain import (
    LangChainInstrumentor
)


def setup_tracing(project_name: str = "ai-physicist"):

    tracer_provider = register(
        project_name=project_name,
        endpoint="http://127.0.0.1:6006/v1/traces",
        protocol="http/protobuf",
        auto_instrument=False,
        batch=False
    )

    LangChainInstrumentor().instrument(
        tracer_provider=tracer_provider
    )

    return tracer_provider