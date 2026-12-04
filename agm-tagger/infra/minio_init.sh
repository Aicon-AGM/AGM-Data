#!/bin/sh
set -eu
export MC_CONFIG_DIR=/tmp/agm-mc
mc alias set agm http://minio:9000 "$MINIO_ROOT_USER" "$MINIO_ROOT_PASSWORD" >/dev/null
mc mb --ignore-existing agm/agm-assets
mc anonymous set none agm/agm-assets
mc admin policy create agm agm-write-assets /init/write-assets.json
mc admin policy create agm agm-read-assets /init/read-assets.json
mc admin user add agm "$AGM_S3_USER" "$AGM_S3_PASSWORD" >/dev/null
mc admin user add agm "$IMGPROXY_S3_USER" "$IMGPROXY_S3_PASSWORD" >/dev/null
# A repeated attachment can return a nonzero result even when the binding already exists.
attach_policy() {
    policy="$1"
    username="$2"
    if ! mc admin policy attach agm "$policy" --user "$username" >/dev/null 2>&1; then
        # Check the policy list for the exact account and exact policy.
        mc admin user info agm "$username" | awk -F ': *' -v wanted="$policy" '
            $1 == "PolicyName" {n=split($2,p,","); for(i=1;i<=n;i++) if(p[i]==wanted) ok=1}
            END {exit !ok}'
    fi
}
attach_policy agm-write-assets "$AGM_S3_USER"
attach_policy agm-read-assets "$IMGPROXY_S3_USER"
echo "agm-assets is private. Ingest and preview credentials are provisioned."
