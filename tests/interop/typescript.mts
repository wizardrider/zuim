import {ZuimClient, type Capabilities, type Result} from '../../sdk/node/index.mjs';
const client = new ZuimClient({token:'test'});
const check: () => Promise<Capabilities> = () => client.capabilities();
const embed: () => Promise<Result> = () => client.embed(['မြန်မာ']);
void check; void embed;
