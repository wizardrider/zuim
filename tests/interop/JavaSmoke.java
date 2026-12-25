import java.time.Duration;
public class JavaSmoke {
 public static void main(String[] args) throws Exception {
  String url=System.getenv("ZUIM_TEST_URL");
  ZuimClient c=new ZuimClient(url,System.getenv("ZUIM_API_TOKEN"),Duration.ofSeconds(10));
  if(!c.health().contains("ok") || !c.capabilities().contains("synthetic_test") || !c.request("embed","{\"texts\":[\"မြန်မာ\"]}").contains("မြန်မာ"))throw new AssertionError("Unexpected result");
  try {c.request("embed","{\"texts\":[]}");throw new AssertionError("Expected 400");}catch(ZuimClient.ApiException e){if(e.status!=400)throw e;}
  try {new ZuimClient(url,"wrong",Duration.ofSeconds(10)).health();throw new AssertionError("Expected 401");}catch(ZuimClient.ApiException e){if(e.status!=401)throw e;}
 }
}
