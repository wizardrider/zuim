# Integrate ZUIM from any software

Use one shared inference service rather than loading a separate model per application or language. Clients are source-based reference transports; no Composer, Maven, npm, Go module or PyPI package has been published. PHP 8+, Java 11+, Go 1.21+, Node.js 20+, TypeScript with NodeNext, and Python 3.11+ are the intended client environments. Tested versions are recorded in the development test environment, not a compatibility matrix. Other languages (C#, Rust, Ruby, Kotlin, Swift, Dart) may call the same REST API; dedicated clients are not included for them.

Start the service following [API setup](../api/README.md), provide `ZUIM_API_TOKEN` to the client process, and check capabilities before inference. Example calls show the current working health route. Embedding and other AI calls return 503 until a qualified model backend is integrated.

## PHP

```php
require 'sdk/php/ZuimClient.php';
$client = new ZuimClient(getenv('ZUIM_API_TOKEN'));
print_r($client->capabilities());
// After model qualification: $client->embed(['မြန်မာ']);
```

## Java

Compile `sdk/java/ZuimClient.java` with your application. The reference client uses JDK HTTP transport and accepts JSON strings; use your application's JSON library for safe construction and parsing.

```java
var client = new ZuimClient("http://127.0.0.1:8765",
    System.getenv("ZUIM_API_TOKEN"), java.time.Duration.ofSeconds(10));
System.out.println(client.capabilities());
// After qualification: client.request("embed", "{\"texts\":[\"hello\"]}");
```

## Go

The local `sdk/go` module is named `zuimclient`. Use a local module replacement (`replace zuimclient => ./sdk/go` if the app lives in the repository root), then import it in your application.

```go
client, err := zuimclient.New("http://127.0.0.1:8765", os.Getenv("ZUIM_API_TOKEN"), 10*time.Second)
if err != nil { return err }
result, err := client.Capabilities(context.Background())
if err != nil { return err }
fmt.Println(string(result))
```

Use `Request(ctx, route, payload)` for every operation; `Embed` is also provided.

## Node.js / TypeScript

```js
import { ZuimClient } from './sdk/node/index.mjs';
const client = new ZuimClient({token: process.env.ZUIM_API_TOKEN});
console.log(await client.capabilities());
// After qualification: await client.embed(['မြန်မာ']);
```

TypeScript declarations are adjacent to the ESM file. These clients are intended for server-side use, not embedding credentials in frontend bundles.

## Python

```python
import os
from zuim.client import ZuimClient
client = ZuimClient(os.environ['ZUIM_API_TOKEN'])
print(client.capabilities())
# After qualification: client.embed(['မြန်မာ'])
```

## Raw HTTP (any language)

```sh
curl -H "Authorization: Bearer $ZUIM_API_TOKEN" http://127.0.0.1:8765/v1/capabilities
```

## Verification

`python -m pytest -q` exercises Python unit and HTTP tests. `python scripts/test_interop.py` invokes the installed PHP, Java, Node.js, Go and TypeScript toolchains against a temporary loopback server with a synthetic fixture. It does not download models or test intelligence quality. A production integration must independently qualify the backend and its resource use.

## Native embedding versus API

The implemented direct connection is via HTTP. Native in-process C ABI, JNI, PHP extensions, Go CGO, Node N-API, gRPC, package publishing, TLS gateway, and mobile SDKs remain optional future work. Native bindings should reuse one model instance and be benchmarked against the existing 1 GiB preferred / 2 GiB upper inference target rather than loading duplicate weights.
