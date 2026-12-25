import java.net.URI;
import java.net.http.*;
import java.time.Duration;
import java.io.IOException;
import java.util.Set;

/** Dependency-free Java 11+ transport. JSON encoding/decoding belongs to the caller. */
public final class ZuimClient {
    private final String base, token;
    private final HttpClient client;
    private final Duration timeout;
    private static final Set<String> OPS=Set.of("embed","classify","rank","select-tool","extract","generate","analyze");
    public ZuimClient(String base,String token,Duration timeout){
        URI u=URI.create(base);
        String path=u.getPath();
        if(u.getHost()==null || u.getUserInfo()!=null || u.getQuery()!=null || u.getFragment()!=null || !(path.isEmpty()||path.equals("/")) || !("https".equals(u.getScheme()) || ("http".equals(u.getScheme()) && Set.of("localhost","127.0.0.1","[::1]").contains(u.getHost())))) throw new IllegalArgumentException("Require HTTPS or loopback HTTP");
        if(token==null || token.isBlank() || timeout.isZero() || timeout.isNegative()) throw new IllegalArgumentException("Token and positive timeout required");
        this.base=base.replaceFirst("/$", "");this.token=token;this.timeout=timeout;
        this.client=HttpClient.newBuilder().connectTimeout(timeout).followRedirects(HttpClient.Redirect.NEVER).build();
    }
    public static final class ApiException extends IOException { public final int status; public ApiException(int status){super("ZUIM HTTP "+status);this.status=status;} }
    public String request(String route,String json) throws IOException, InterruptedException {
        if(!OPS.contains(route) && !(json==null && Set.of("health","capabilities").contains(route))) throw new IllegalArgumentException("Unknown route");
        HttpRequest.Builder b=HttpRequest.newBuilder(URI.create(base+"/v1/"+route)).timeout(timeout).header("Authorization","Bearer "+token).header("Content-Type","application/json");
        HttpResponse<String> res=client.send(json==null?b.GET().build():b.POST(HttpRequest.BodyPublishers.ofString(json)).build(),HttpResponse.BodyHandlers.ofString());
        if(res.statusCode()<200 || res.statusCode()>=300) throw new ApiException(res.statusCode());
        return res.body();
    }
    public String health() throws IOException,InterruptedException {return request("health",null);}
    public String capabilities() throws IOException,InterruptedException {return request("capabilities",null);}
}
