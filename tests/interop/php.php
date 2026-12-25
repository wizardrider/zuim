<?php
require __DIR__.'/../../sdk/php/ZuimClient.php';
$c=new ZuimClient(getenv('ZUIM_API_TOKEN'),getenv('ZUIM_TEST_URL'));
if ($c->health()['status']!=='ok' || $c->capabilities()['model_status']!=='synthetic_test' || $c->embed(['မြန်မာ'])['result']['echo']['texts']!==['မြန်မာ']) throw new Exception('Unexpected result');
try {$c->embed([]);throw new Exception('Expected 400');}catch(RuntimeException $e){if($e->getCode()!==400)throw $e;}
try {(new ZuimClient('wrong',getenv('ZUIM_TEST_URL')))->health();throw new Exception('Expected 401');}catch(RuntimeException $e){if($e->getCode()!==401)throw $e;}
