using InterpolatIt.Core.World;

namespace InterpolatIt.Core.Tests;

public sealed class ShotAnalysisTests
{
    private const int Width = 160, Height = 90;

    /// <summary>A window with a film in the middle: the frame around it never changes, the film shows moving stripes.</summary>
    private static byte[] Window(PixelArea film, int phase, int brightness = 120)
    {
        var picture = new byte[Width * Height * 4];
        for (int y = 0; y < Height; y++)
            for (int x = 0; x < Width; x++)
            {
                bool inside = x >= film.X && x < film.X + film.Width && y >= film.Y && y < film.Y + film.Height;
                byte value = inside ? (byte)(brightness + 40 * Math.Sin((x + y + phase) * .5)) : (byte)30;
                int p = (y * Width + x) * 4;
                picture[p] = picture[p + 1] = picture[p + 2] = value;
                picture[p + 3] = 255;
            }
        return picture;
    }

    [Fact]
    public void The_film_is_found_inside_the_window()
    {
        var film = new PixelArea(20, 15, 120, 60);
        var changed = new bool[Width * Height];
        double difference = ShotAnalysis.Compare(Window(film, 0), Window(film, 5), changed);
        Assert.True(difference > 3);
        var found = ShotAnalysis.FilmArea(changed, Width, Height);
        Assert.NotNull(found);
        Assert.InRange(found.Value.X, 19, 22);
        Assert.InRange(found.Value.Y, 14, 17);
        Assert.InRange(found.Value.Width, 116, 121);
        Assert.InRange(found.Value.Height, 57, 61);
    }

    [Fact]
    public void A_still_window_and_a_small_button_are_no_film()
    {
        var changed = new bool[Width * Height];
        Assert.Null(ShotAnalysis.FilmArea(changed, Width, Height));
        for (int y = 40; y < 48; y++) for (int x = 70; x < 82; x++) changed[y * Width + x] = true;
        Assert.Null(ShotAnalysis.FilmArea(changed, Width, Height));
    }

    [Fact]
    public void A_dark_part_does_not_cut_the_film_in_two()
    {
        var changed = new bool[Width * Height];
        for (int y = 10; y < 80; y++) for (int x = 0; x < Width; x++) changed[y * Width + x] = y is < 40 or > 45;
        var found = ShotAnalysis.FilmArea(changed, Width, Height);
        Assert.Equal(new PixelArea(0, 10, Width, 70), found);
    }

    [Fact]
    public void The_shot_begins_at_the_last_cut()
    {
        var steps = Enumerable.Range(0, 60).Select(i => new ShotStep(i * .04, 2 + i % 3, .05)).ToList();
        Assert.Equal(double.NegativeInfinity, ShotAnalysis.ShotStart(steps));
        steps[20] = new ShotStep(20 * .04, 40, .9);
        steps[41] = new ShotStep(41 * .04, 35, .8);
        Assert.Equal(41 * .04, ShotAnalysis.ShotStart(steps), 6);
    }

    [Fact]
    public void The_shot_around_a_moment_ends_at_the_next_cut()
    {
        var steps = Enumerable.Range(0, 90).Select(i => new ShotStep(i * .04, 2 + i % 3, .05)).ToList();
        Assert.Equal((double.NegativeInfinity, double.PositiveInfinity), ShotAnalysis.ShotAround(steps, 1));
        steps[20] = new ShotStep(20 * .04, 40, .9);
        steps[60] = new ShotStep(60 * .04, 35, .8);
        Assert.Equal((20 * .04, 60 * .04), ShotAnalysis.ShotAround(steps, 40 * .04));
        Assert.Equal((60 * .04, double.PositiveInfinity), ShotAnalysis.ShotAround(steps, 80 * .04));
    }

    [Fact]
    public void A_pause_does_not_count_as_film_time()
    {
        double stood = 0, moving = -1;
        foreach (double time in new[] { 100, 100.04, 100.08, 190.08, 190.12, 400 })
        {
            stood = ShotAnalysis.Stood(stood, time, moving);
            moving = time - stood;
        }
        Assert.Equal(100 + 5 * .04, moving, 6);
    }

    [Fact]
    public void A_short_shot_gives_its_pictures_closer_together()
    {
        double[] Every(double seconds, int count) => [.. Enumerable.Range(1, count).Select(i => i * seconds)];
        var wide = ShotAnalysis.Beside(Every(.2, 40), 10, .4);              // eight seconds: ten pictures .4 s apart
        Assert.Equal(Enumerable.Range(0, 10).Select(i => i * 2 + 1), wide);
        Assert.Equal(10, ShotAnalysis.Beside(Every(.2, 12), 10, .4).Count); // 2.4 seconds: still ten
        Assert.Equal(5, ShotAnalysis.Beside(Every(.2, 5), 10, .4).Count);   // one second: all it has
        Assert.Empty(ShotAnalysis.Beside([], 10, .4));
    }

    [Fact]
    public void A_picture_with_the_players_controls_gives_way_to_its_neighbour()
    {
        var film = new PixelArea(0, 0, Width, Height);
        var plain = Window(film, 0);
        var paused = plain.ToArray();
        for (int y = 78; y < 80; y++) for (int x = 0; x < Width; x++) for (int c = 0; c < 3; c++) paused[(y * Width + x) * 4 + c] = x < 90 ? (byte)5 : (byte)250;
        int[] none = ShotAnalysis.LevelLines(plain, Width, film), bar = ShotAnalysis.LevelLines(paused, Width, film);
        Assert.Empty(none);
        Assert.Contains(bar, row => row is 78 or 79);
        Assert.Equal(1, ShotAnalysis.WithoutControls([(0, none), (.4, none), (.8, bar), (1, bar)], 3));
        Assert.Equal(3, ShotAnalysis.WithoutControls([(0, bar), (.4, bar), (.8, bar), (1, bar)], 3));      // a line of the film itself
        Assert.Equal(1, ShotAnalysis.WithoutControls([(0, none), (1, none)], 1));
        Assert.Equal(1, ShotAnalysis.WithoutControls([(0, none), (9, bar)], 1));                           // too far away to be the same moment
    }

    [Fact]
    public void Pictures_with_the_players_controls_are_left_out_unless_they_are_most()
    {
        int[] bar = [700], none = [];
        Assert.Equal([0, 1, 2, 5], ShotAnalysis.Clean([(0, none), (1, none), (2, none), (3, bar), (4, bar), (5, none)]));
        Assert.Equal([0, 1, 2], ShotAnalysis.Clean([(0, bar), (1, bar), (2, bar)]));                    // a line of the film
        Assert.Equal([0, 1, 2], ShotAnalysis.Clean([(0, [100]), (1, [140]), (2, [180])]));              // the camera moves up
        Assert.Equal([0], ShotAnalysis.Clean([(0, bar)]));
    }

    [Fact]
    public void What_the_player_draws_over_a_paused_film_is_recognised_when_it_goes_on()
    {
        var film = new PixelArea(0, 0, Width, Height);
        byte[] Controls(byte[] picture)                                     // a dark, half transparent bar and a button
        {
            var drawn = picture.ToArray();
            for (int y = 0; y < Height; y++)
                for (int x = 0; x < Width; x++)
                    for (int c = 0, p = (y * Width + x) * 4; c < 3; c++)
                        if (y >= 78) drawn[p + c] = (byte)(drawn[p + c] * .2);
                        else if (x is > 70 and < 90 && y is > 35 and < 55) drawn[p + c] = 250;
            return drawn;
        }
        byte[] plain = Window(film, 0), paused = Controls(plain), later = Window(film, 7);
        Assert.False(ShotAnalysis.ShowsControls(later, plain, paused, Width, film));
        Assert.True(ShotAnalysis.ShowsControls(Controls(later), plain, paused, Width, film));
        Assert.False(ShotAnalysis.ShowsControls(Controls(later), plain, plain, Width, film));               // nothing was drawn
    }

    [Fact]
    public void Black_borders_of_the_video_are_cut_off()
    {
        var picture = Window(new PixelArea(0, 0, Width, Height), 0);
        for (int y = 0; y < Height; y++) for (int x = 0; x < Width; x++) if (x < 7 || x >= 150) for (int c = 0; c < 3; c++) picture[(y * Width + x) * 4 + c] = 3;
        Assert.Equal(new PixelArea(9, 0, 139, Height), ShotAnalysis.WithoutBlackEdges(picture, Width, new PixelArea(0, 0, Width, Height)));
        var dark = new byte[picture.Length];
        Assert.True(ShotAnalysis.WithoutBlackEdges(dark, Width, new PixelArea(0, 0, Width, Height)).Width > Width / 2);
    }

    [Fact]
    public void Fast_movement_is_no_cut()
    {
        var steps = Enumerable.Range(0, 60).Select(i => new ShotStep(i * .04, i > 30 ? 22 + i % 4 : 2, .3)).ToList();
        Assert.Equal(double.NegativeInfinity, ShotAnalysis.ShotStart(steps.Skip(33).ToList()));
    }

    [Fact]
    public void Colours_tell_two_places_apart()
    {
        var film = new PixelArea(0, 0, Width, Height);
        var dark = ShotAnalysis.Histogram(Window(film, 0, 60));
        Assert.True(ShotAnalysis.Distance(dark, ShotAnalysis.Histogram(Window(film, 9, 60))) < .1);
        Assert.True(ShotAnalysis.Distance(dark, ShotAnalysis.Histogram(Window(film, 0, 190))) > 1);
        Assert.Equal(1, dark.Sum(), 3);
    }

    [Fact]
    public void A_blurred_picture_is_less_sharp()
    {
        var sharp = Window(new PixelArea(0, 0, Width, Height), 0);
        var soft = sharp.ToArray();
        for (int i = 8; i + 8 < soft.Length; i++) soft[i] = (byte)((sharp[i - 8] + sharp[i - 4] + sharp[i] + sharp[i + 4] + sharp[i + 8]) / 5);
        Assert.True(ShotAnalysis.Sharpness(sharp, Width, Height) > 1.3 * ShotAnalysis.Sharpness(soft, Width, Height));
    }

    [Theory]
    [InlineData(5, 8, 5)]
    [InlineData(75, 23, 23)]
    [InlineData(24, 23, 23)]
    [InlineData(9, 3, 3)]
    public void Pictures_are_spread_over_the_shot_and_the_last_stays(int count, int most, int expected)
    {
        var chosen = ShotAnalysis.Spread(count, most);
        Assert.Equal(expected, chosen.Count);
        Assert.Equal(0, chosen[0]);
        Assert.Equal(count - 1, chosen[^1]);
    }
}

public sealed class WorldKitTests
{
    private const long Gigabyte = 1L << 30;

    [Theory]
    [InlineData(0x10DE, "NVIDIA GeForce RTX 2080 SUPER", 8, 32, true)]
    [InlineData(0x10DE, "NVIDIA GeForce RTX 5090", 32, 64, true)]
    [InlineData(0x10DE, "NVIDIA GeForce RTX 2060", 6, 32, false)]
    [InlineData(0x10DE, "NVIDIA GeForce GTX 1080 Ti", 11, 32, false)]
    [InlineData(0x1002, "AMD Radeon RX 7900 XTX", 24, 32, false)]
    [InlineData(0x10DE, "NVIDIA GeForce RTX 4070", 12, 8, false)]
    public void Only_a_strong_card_is_offered_the_feature(uint vendor, string card, int video, int memory, bool suits)
        => Assert.Equal(suits, WorldKit.Suits(vendor, card, video * Gigabyte - (200L << 20), memory * Gigabyte - (100L << 20)));

    [Fact]
    public void Reports_are_read_and_other_lines_are_not()
    {
        var step = WorldReport.Read("""{"step": "place", "share": 0.42, "left": 131, "text": "3 kész"}""");
        Assert.Equal(("place", .42, 131), (step!.Step, step.Share, step.Left));
        Assert.True(WorldReport.Read("""{"done": true, "file": "C:\\a.js", "seconds": 412, "open": true, "people": 2, "things": 1}""")!.Done);
        Assert.Equal("video_memory", WorldReport.Read("""{"error": "video_memory", "text": "OutOfMemoryError"}""")!.Error);
        Assert.Null(WorldReport.Read("  [  12 mp] kamera 1.60 m magasan"));
        Assert.Null(WorldReport.Read("""{"step": "pla"""));
    }

    [Fact]
    public void The_list_of_the_viewer_is_read()
    {
        var worlds = WorldKit.ReadList("""LIST=[{"name": "w1", "title": "Előcsarnok"}, {"name": "../x", "title": "no"}];""");
        Assert.Equal([new BuiltWorld("w1", "Előcsarnok")], worlds);
        Assert.Empty(WorldKit.ReadList("LIST=[{"));
    }

    [Fact]
    public void Only_changed_builder_files_are_brought_up_to_date()
    {
        string folder = Directory.CreateTempSubdirectory("world").FullName;
        try
        {
            string shipped = Path.Combine(folder, "shipped"), root = Path.Combine(folder, "root");
            Directory.CreateDirectory(Path.Combine(shipped, "scripts"));
            Directory.CreateDirectory(Path.Combine(shipped, "viewer"));
            Directory.CreateDirectory(Path.Combine(root, "scripts"));
            File.WriteAllText(Path.Combine(shipped, "scripts", "world.py"), "new");
            File.WriteAllText(Path.Combine(shipped, "scripts", "same.py"), "same");
            File.WriteAllText(Path.Combine(shipped, "viewer", "index.html"), "page");
            File.WriteAllText(Path.Combine(root, "scripts", "world.py"), "old");
            File.WriteAllText(Path.Combine(root, "scripts", "same.py"), "same");
            var kit = new WorldKit(root);
            Assert.Equal(2, kit.Refresh(shipped));
            Assert.Equal("new", File.ReadAllText(kit.Script));
            Assert.Equal(0, kit.Refresh(shipped));
            Assert.Equal(0, kit.Refresh(Path.Combine(folder, "nothing")));
            Assert.False(kit.Installed);
        }
        finally { Directory.Delete(folder, recursive: true); }
    }

    [Fact]
    public void Unfinished_worlds_are_found_by_their_own_names_only()
    {
        string root = Directory.CreateTempSubdirectory("world").FullName;
        try
        {
            var kit = new WorldKit(root);
            Assert.Empty(kit.Unfinished());
            Directory.CreateDirectory(kit.PicturesOf("w20261223-172409"));
            Directory.CreateDirectory(kit.PicturesOf("holiday"));
            string work = Directory.CreateDirectory(Path.Combine(root, "out")).FullName;
            Directory.CreateDirectory(Path.Combine(work, "v4_w20261223-172409"));
            foreach (string file in new[] { "saved_w20261223-180000.pkl", "world_w20261223-190000.log", "bare_holiday.png", "speed.json", "xw20261223-200000.pkl" })
                File.WriteAllText(Path.Combine(work, file), "");
            Assert.Equal(["w20261223-172409", "w20261223-180000"], kit.Unfinished());
        }
        finally { Directory.Delete(root, recursive: true); }
    }

    [Fact]
    public void A_new_name_is_a_safe_name()
    {
        Assert.True(WorldKit.IsName(WorldKit.NewName(new DateTime(2026, 12, 23, 4, 5, 6))));
        Assert.False(WorldKit.IsName("a b"));
        Assert.False(WorldKit.IsName("..\\x"));
        Assert.False(WorldKit.IsName(""));
    }
}
