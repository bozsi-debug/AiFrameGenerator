using System.IO.Compression;
using System.Net;
using System.Security.Cryptography;
using InterpolatIt.Core.World;

namespace InterpolatIt.Core.Tests;

public sealed class WorldSetupTests : IDisposable
{
    private readonly string _root = Directory.CreateTempSubdirectory("setup").FullName;
    private readonly Server _server = new();

    public void Dispose() => Directory.Delete(_root, recursive: true);

    /// <summary>Serves files from memory, with ranges. Can break off an answer after some bytes.</summary>
    private sealed class Server : HttpMessageHandler
    {
        public Dictionary<string, byte[]> Files { get; } = [];
        public Queue<int> BreakAfter { get; } = new();
        public List<string> Asked { get; } = [];
        public bool Ranges { get; set; } = true;

        protected override Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken cancel)
        {
            string name = request.RequestUri!.AbsolutePath.TrimStart('/');
            long from = Ranges ? request.Headers.Range?.Ranges.First().From ?? 0 : 0;
            Asked.Add($"{name}@{from}");
            if (!Files.TryGetValue(name, out var data)) return Task.FromResult(new HttpResponseMessage(HttpStatusCode.NotFound));
            var body = data[(int)from..];
            if (BreakAfter.TryDequeue(out int bytes)) body = body[..Math.Min(bytes, body.Length)];
            return Task.FromResult(new HttpResponseMessage(from > 0 ? HttpStatusCode.PartialContent : HttpStatusCode.OK) { Content = new ByteArrayContent(body) });
        }
    }

    private WorldFile Offer(string kind, string path, byte[] data, int part = int.MaxValue)
    {
        var sources = new List<string>();
        for (int at = 0, i = 0; at < data.Length; at += part, i++)
        {
            string name = $"{path.Replace('/', '-')}.{i}";
            _server.Files[name] = data[at..Math.Min(data.Length, part == int.MaxValue ? data.Length : at + part)];
            sources.Add("https://files.test/" + name);
            if (part == int.MaxValue) break;
        }
        return new WorldFile { Kind = kind, Path = path, Size = data.Length, Sha256 = Convert.ToHexStringLower(SHA256.HashData(data)), Sources = [.. sources] };
    }

    private static byte[] Noise(int length, int seed)
    {
        var data = new byte[length];
        new Random(seed).NextBytes(data);
        return data;
    }

    private Task Install(WorldFiles list, Func<string[], CancellationToken, Task<int>>? python = null)
        => new WorldSetup(_root, list, _server).InstallAsync(python ?? ((_, _) => Task.FromResult(0)), null, CancellationToken.None);

    [Fact]
    public async Task A_broken_download_goes_on_where_it_stopped_also_across_parts()
    {
        var data = Noise(250_000, 1);
        var list = new WorldFiles { Part = 100_000, Files = [Offer("file", "models/a/net.bin", data, 100_000)] };
        _server.BreakAfter.Enqueue(60_000);
        await Install(list);
        Assert.Equal(data, File.ReadAllBytes(Path.Combine(_root, "models", "a", "net.bin")));
        Assert.Equal(["models-a-net.bin.0@0", "models-a-net.bin.0@60000", "models-a-net.bin.1@0", "models-a-net.bin.2@0"], _server.Asked);
        Assert.False(Directory.Exists(Path.Combine(_root, "download")));
        _server.Asked.Clear();
        await Install(list);
        Assert.Empty(_server.Asked);                                        // what is there is not fetched again
    }

    [Fact]
    public async Task A_server_without_ranges_starts_again()
    {
        var data = Noise(90_000, 2);
        _server.Ranges = false;
        _server.BreakAfter.Enqueue(50_000);
        await Install(new WorldFiles { Files = [Offer("file", "models/b.bin", data)] });
        Assert.Equal(data, File.ReadAllBytes(Path.Combine(_root, "models", "b.bin")));
    }

    [Fact]
    public async Task A_file_with_a_wrong_checksum_never_gets_its_name()
    {
        var file = Offer("file", "models/c.bin", Noise(1000, 3)) with { Sha256 = new string('0', 64) };
        await Assert.ThrowsAsync<IOException>(() => Install(new WorldFiles { Files = [file] }));
        Assert.False(File.Exists(Path.Combine(_root, "models", "c.bin")));
        Assert.Throws<InvalidDataException>(() => Install(new WorldFiles { Files = [file with { Path = "../out.bin" }] }).GetAwaiter().GetResult());
    }

    [Fact]
    public async Task Archives_are_unpacked_and_the_packages_are_installed_together()
    {
        using var packed = new MemoryStream();
        using (var zip = new ZipArchive(packed, ZipArchiveMode.Create, leaveOpen: true))
        using (var entry = new StreamWriter(zip.CreateEntry("da3-src/a.py").Open())) entry.Write("print()");
        string site = Path.Combine(_root, "python", "Lib", "site-packages", "torch", "lib");
        string[] asked = [];
        var list = new WorldFiles { Files = [Offer("zip", "code.zip", packed.ToArray()), Offer("wheel", "x-1.whl", Noise(500, 4)), Offer("wheel", "y-1.whl", Noise(600, 5))] };
        await Install(list, (arguments, _) =>
        {
            asked = arguments;
            Assert.Equal(2, File.ReadAllLines(arguments[^1]).Length);
            Directory.CreateDirectory(site);
            File.WriteAllText(Path.Combine(site, "big.lib"), "");
            File.WriteAllText(Path.Combine(site, "big.dll"), "");
            File.WriteAllText(Path.Combine(_root, "python", "python.exe"), "");
            return Task.FromResult(0);
        });
        Assert.Contains("--no-index", asked);
        Assert.True(File.Exists(Path.Combine(_root, "da3-src", "a.py")));
        Assert.False(File.Exists(Path.Combine(site, "big.lib")));
        Assert.True(File.Exists(Path.Combine(site, "big.dll")));
        Assert.True(WorldSetup.IsComplete(_root, list));
        Assert.Equal(0, new WorldSetup(_root, list).Missing());
        await Assert.ThrowsAsync<IOException>(() => Install(new WorldFiles { Files = [Offer("wheel", "z-1.whl", Noise(500, 6))] }, (_, _) => Task.FromResult(1)));
        Assert.False(WorldSetup.IsComplete(_root, list));                   // a setup is under way again
    }

    [Fact]
    public void The_list_that_comes_with_the_program_is_whole()
    {
        string folder = AppContext.BaseDirectory;
        while (!File.Exists(Path.Combine(folder, "world", "files.json"))) folder = Path.GetDirectoryName(folder)!;
        var list = WorldFiles.Read(Path.Combine(folder, "world", "files.json"))!;
        Assert.InRange(list.DownloadBytes, 10_000_000_000, 16_000_000_000);
        Assert.Single(list.Files, file => file.Kind == "python");
        Assert.All(list.Files, file =>
        {
            Assert.Equal(64, file.Sha256.Length);
            Assert.All(file.Sources, source => Assert.StartsWith("https://", source));
            Assert.Equal(file.Sources.Length == 1 ? 1 : (int)((file.Size - 1) / list.Part) + 1, file.Sources.Length);
        });
    }
}
