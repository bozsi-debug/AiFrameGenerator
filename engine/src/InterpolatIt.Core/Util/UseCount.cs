namespace InterpolatIt.Core.Util;

/// <summary>
/// Users of something that another thread may free at any moment. Freeing waits for the last user to finish, and
/// once it has been asked for nobody new gets in. Whoever is told to free (by <see cref="RequestFree"/> or
/// <see cref="Leave"/> returning true) does it, exactly once.
/// </summary>
public sealed class UseCount
{
    private readonly Lock _lock = new();
    private int _users;
    private bool _freeing;

    /// <summary>Starts a use; false once freeing has been asked for. Each true must be matched by <see cref="Leave"/>.</summary>
    public bool TryEnter()
    {
        lock (_lock)
        {
            if (_freeing) return false;
            _users++;
            return true;
        }
    }

    /// <summary>Ends a use. True: freeing was asked for meanwhile and this was the last user, so free it now.</summary>
    public bool Leave()
    {
        lock (_lock)
        {
            if (_users <= 0) throw new InvalidOperationException("Leave without a matching TryEnter.");
            return --_users == 0 && _freeing;
        }
    }

    /// <summary>Asks for freeing. True: nobody is using it, so free it now; otherwise the last user is told to.</summary>
    public bool RequestFree()
    {
        lock (_lock)
        {
            if (_freeing) return false;
            _freeing = true;
            return _users == 0;
        }
    }
}
