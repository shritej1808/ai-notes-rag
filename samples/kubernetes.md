# Kubernetes notes

## Pods and deployments
A Pod is the smallest deployable unit; it wraps one or more containers that share a network namespace and volumes.
A Deployment manages a ReplicaSet and performs rolling updates by gradually replacing old pods with new ones.

## Probes
A liveness probe tells the kubelet when to restart a container. A readiness probe controls whether a pod receives
traffic from a Service. A startup probe disables the other two until a slow-starting app has finished booting.

## Debugging CrashLoopBackOff
CrashLoopBackOff means the container keeps exiting and the kubelet backs off between restarts.
Check `kubectl logs <pod> --previous` for the last crash, then `kubectl describe pod` for events such as OOMKilled.
An OOMKilled container needs a higher memory limit or a fix for the memory leak.

## Services
A ClusterIP Service gives a stable virtual IP inside the cluster. NodePort exposes a port on every node.
An Ingress routes external HTTP traffic to Services by host and path.
