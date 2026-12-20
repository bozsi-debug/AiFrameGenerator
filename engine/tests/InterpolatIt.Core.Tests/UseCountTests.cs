using InterpolatIt.Core.Util;

namespace InterpolatIt.Core.Tests;

public class UseCountTests
{
    [Fact]
    public void Unused_it_is_freed_at_once()
    {
        var count = new UseCount();
        Assert.True(count.RequestFree());
        Assert.False(count.RequestFree());      // only once
    }

    [Fact]
    public void In_use_the_last_user_frees_it()
    {
        var count = new UseCount();
        Assert.True(count.TryEnter());
        Assert.True(count.TryEnter());
        Assert.False(count.RequestFree());
        Assert.False(count.Leave());
        Assert.True(count.Leave());
    }

    [Fact]
    public void Nobody_gets_in_once_freeing_was_asked_for()
    {
        var count = new UseCount();
        Assert.True(count.TryEnter());
        Assert.False(count.RequestFree());
        Assert.False(count.TryEnter());
        Assert.True(count.Leave());
    }

    [Fact]
    public void Leaving_without_entering_is_an_error()
        => Assert.Throws<InvalidOperationException>(() => new UseCount().Leave());

    [Fact]
    public async Task Under_contention_it_is_freed_exactly_once_and_never_while_in_use()
    {
        for (int round = 0; round < 200; round++)
        {
            var count = new UseCount();
            int inside = 0, freed = 0, usedAfterFree = 0;
            void Free()
            {
                if (Volatile.Read(ref inside) != 0) Interlocked.Increment(ref usedAfterFree);
                Interlocked.Increment(ref freed);
            }
            var users = Enumerable.Range(0, 4).Select(_ => Task.Run(() =>
            {
                for (int i = 0; i < 200; i++)
                {
                    if (!count.TryEnter()) return;
                    Interlocked.Increment(ref inside);
                    if (Volatile.Read(ref freed) != 0) Interlocked.Increment(ref usedAfterFree);
                    Interlocked.Decrement(ref inside);
                    if (Volatile.Read(ref freed) != 0) Interlocked.Increment(ref usedAfterFree);   // freed while still counted
                    if (count.Leave()) Free();
                }
            })).ToArray();
            if (count.RequestFree()) Free();
            await Task.WhenAll(users);
            Assert.Equal(1, freed);
            Assert.Equal(0, usedAfterFree);
        }
    }
}
