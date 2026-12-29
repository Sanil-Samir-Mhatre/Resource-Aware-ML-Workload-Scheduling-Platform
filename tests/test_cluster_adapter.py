from controller.runtime import pod_manifest

def test_pod_security_and_gpu_placement():
    spec = dict(image="training:test", command=["python","train.py"], iterations=10, gpus=2)
    pod = pod_manifest("p", "job", "uid", 1, spec, node="gpu-node")
    cfg = pod["spec"]
    assert cfg["automountServiceAccountToken"] is False
    assert cfg["securityContext"]["runAsNonRoot"] is True
    container = cfg["containers"][0]
    assert container["resources"]["limits"]["nvidia.com/gpu"] == "1"
    assert container["volumeMounts"][0]["subPath"] == "uid"
    assert cfg["affinity"]["nodeAffinity"]["requiredDuringSchedulingIgnoredDuringExecution"]["nodeSelectorTerms"][0]["matchFields"][0]["values"] == ["gpu-node"]
    default = pod_manifest("p", "job", "uid", 0, spec, allowed_nodes=["a","b"])
    assert "schedulerName" not in default["spec"]  # Kubernetes default scheduler
