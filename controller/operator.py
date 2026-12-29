"""Run with: kopf run -m controller.operator --namespace waitguard"""
import asyncio
import json
import os
import kopf
from kubernetes import client, config
from core.models import Node
from controller.runtime import Runtime

@kopf.on.startup()
async def startup(settings, **_):
    settings.posting.enabled = False
    try:
        config.load_incluster_config()
    except config.ConfigException:
        config.load_kube_config()
    nodes = [Node(**n) for n in json.loads(os.environ["WAITGUARD_NODES"])]
    runtime = Runtime(client.CoreV1Api(), client.CustomObjectsApi(),
                      os.environ.get("WAITGUARD_NAMESPACE", "waitguard"), nodes,
                      os.environ.get("WAITGUARD_ROOT", "/data"),
                      float(os.environ.get("ROUND_SECONDS", "30")))
    async def loop():
        while True:
            try:
                if os.environ.get("WAITGUARD_KWOK") == "1":
                    from controller.kwok import tick
                    await asyncio.to_thread(tick, runtime)
                await asyncio.to_thread(runtime.poll)
            except Exception:
                import logging
                logging.exception("Reconciliation failed")
            await asyncio.sleep(2)
    global task
    task = asyncio.create_task(loop())

@kopf.on.cleanup()
async def cleanup(**_):
    task.cancel()
