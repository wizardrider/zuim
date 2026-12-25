import {ZuimClient} from '../../sdk/node/index.mjs';
import assert from 'node:assert/strict';
const c=new ZuimClient({token:process.env.ZUIM_API_TOKEN,baseUrl:process.env.ZUIM_TEST_URL});
assert.equal((await c.health()).status,'ok');
assert.equal((await c.capabilities()).model_status,'synthetic_test');
assert.deepEqual((await c.embed(['မြန်မာ'])).result.echo.texts,['မြန်မာ']);
await assert.rejects(c.embed([]),{status:400});
await assert.rejects(new ZuimClient({token:'wrong',baseUrl:process.env.ZUIM_TEST_URL}).health(),{status:401});
