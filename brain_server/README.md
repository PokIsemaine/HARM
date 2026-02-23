# Brain Server

## grpc

```
python -m grpc_tools.protoc \
  --proto_path=$SERVERLESS_BALLISTA_DIR/ballista/core/proto \
  --python_out=$SERVERLESS_BALLISTA_DIR/brain_server/src/proto \
  --grpc_python_out=$SERVERLESS_BALLISTA_DIR/brain_server/src/proto \
  submit_context.proto brain_server.proto
```